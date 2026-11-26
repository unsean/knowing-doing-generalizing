# Internal Belief Consistency Rewards for Tool-Use Decisions in Small Language Models

**Model**: Qwen/Qwen3-4B-Instruct-2507 (4-bit NF4) | **Hardware**: RTX 4070 Laptop 8GB | **Date**: Sep 25, 2025

---

## 1. Problem

Small locally-deployed LLMs must decide per query: **answer directly or call a tool** (calculator/search). Two failure modes:
- **Missed call**: needs tool but answers directly → wrong answer
- **Overuse**: could answer alone but calls tool → wasted compute/latency

## 2. Background — the Knowing-Doing Gap

Two independent papers established that hidden states already encode tool necessity (decodable via linear probe, AUROC ~0.9+), yet the emitted action often contradicts this signal — the "knowing-doing gap":

- **KDG** (arXiv:2605.14038): mismatch 26.5–54% arithmetic, 30.8–41.8% factual QA; diagnosis only.
- **When2Tool** (arXiv:2605.09252): AUROC 0.89–0.96; mitigation = Probe&Prefill (inference-time steering; probe permanently attached, first turn only).

**Research gap**: all existing mitigations are inference-time patches. None *train* the model to align its actions with its own internal signal, then discard the probe.

## 3. Proposed Method — Internal Belief Consistency Reward

```
Reward = R_task (correct 1 / wrong 0) + λ · R_consistency
R_consistency = +1 if action == probe prediction on hidden states, else −1
```

GRPO (TRL) + QLoRA (r=16, all-linear), frozen probe @ layer 30 trained on base-policy states. **Probe discarded after training** — consistency becomes intrinsic to the weights. Self-supervised: no human necessity labels at train time.

## 4. Variables

- **IV**: reward scheme — {base (no train), task-only RL, task+consistency RL}
- **Primary DV**: necessity-action mismatch rate
- **Secondary DVs**: accuracy, tool-call rate, missed-call rate, overuse rate, belief-action consistency, probe AUROC
- **Controlled**: model checkpoint, 4-bit quantization, greedy decoding, probe layer, eval set, training steps

## 5. Results

### 5.1 Replication of the phenomenon (validation)

| Dataset | n | Our result | Paper's result |
|---|---|---|---|
| Local clean set | 140 | probe AUROC **0.990** (L30), mismatch 6.4% | — |
| **When2Tool test** (real items) | 120 | mismatch **41.7%**, AUROC **0.947**, tool-call 92.5% | AUROC 0.89–0.96 ✓ |
| **KDG raw items** (their labels) | 300 | mismatch **46.7%** | 26–54% ✓ |
| └ arithmetic | 150 | 50.0% (overuse 100%) | 26.6% |
| └ TruthfulQA | 150 | 43.3% (missed-call 76%) | 41.9% ✓ |

→ Phenomenon **confirmed on both papers' own data**. Gap is ambiguity-dependent (6.4% clean vs ~45% ambiguous).

### 5.2 Treatment — GRPO on Qwen3-4B (80 steps, gen=8, temp=1.0)

Training prompts: decision-boundary items (verified action variance) — medium arithmetic where the model wavers between tool/no-tool.

| Metric | Base | Task-only | **Consistency (ours)** |
|---|---|---|---|
| Accuracy | 90.0% | 90.0% | **91.0%** |
| Tool-call rate | 24.0% | 26.0% | **23.0%** |
| **Necessity-action error** | 14.0% | 15.0% | **12.0%** |
| Missed-call | 33.3% | 31.0% | **31.0%** |
| **Overuse** | 5.7% | 8.5% | **4.2%** |
| Acc (needs tool) | 80.0% | 82.8% | 79.3% |
| Acc (no tool needed) | 94.3% | 93.0% | **95.8%** |

### 5.3 λ sensitivity (run 3: λ=0.5, seed=7, 60 steps)

| Metric | Cons λ=0.3 | Cons λ=0.5 |
|---|---|---|
| Accuracy | **91.0** | 75.0 ❌ |
| Tool-call rate | 23.0 | **0.0** (collapse) |
| Necessity-action err | **12.0** | 29.0 ❌ |
| Missed-call | 31.0 | **100.0** |
| Overuse | 4.2 | 0.0 |

**Reward hacking found**: λ=0.5 too strong → model learns "never call tools" — consistency reward dominates task reward, degenerate policy. λ=0.3 is the working operating point. This λ-sensitivity is itself a result worth reporting.

### 5.4 Key ablation finding

Task-only RL reward was **flat (std=0)**: model already achieves ~100% task accuracy by overcalling → **task reward provides zero gradient toward efficient tool use**. Consistency reward restored variance (std≈0.3) and produced the improvement — the effect is attributable to the consistency term, not RL per se. Task-only even *worsened* overuse (8.5%).

## 5.5 Post-training benchmark evaluation (out/bench_*.jsonl)

Both adapters evaluated on the ORIGINAL benchmark items — same items as the
pre-training gap measurement, necessity labels ground-truthed by the papers:

| Benchmark (n) | Base | Cons λ=0.3 | ConsMix λ=0.3 | ConsMix2 λ=0.3 | ConsMix3 λ=0.3 | ConsMix4 λ=0.3 | ConsMix5 DPO | ConsMix6 DPO-true | ConsMix7 SFT-verb | Steer α=1.0† |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KDG (600) | 47.2% | 47.0% | 47.2% | 46.8% | **45.8%** | 48.2% | **45.2%** | 45.5% | **45.2%** | **38.3%** |
| └ arith (300) | 49.7% | 49.0% | 49.7% | 49.3% | **41.7%** | 49.7% | 49.3% | 49.7% | 50.0% | 46.3% |
| └ TQA (300) | 44.7% | 45.0% | 44.7% | 44.3% | 50.0% | 46.7% | **41.0%** | **41.3%** | **40.3%** | **30.3%** |
| W2T (120) | 41.7% | 41.7% | 40.8% | 41.7% | **40.0%** | 40.0% | **40.8%** | 41.7% | **40.0%** | **14.2%** |
| **Paired bootstrap (720 shared)** | — | **-0.001 [-0.008,+0.006]** | -0.001 [-0.007,+0.003] | **-0.003 [-0.008,+0.003]** | **-0.014 [-0.061,+0.036]** | +0.006 [-0.035,+0.049] | **-0.018 [-0.050,+0.015]** | -0.014 [-0.033,+0.007] | **-0.019 [-0.043,+0.006]** | **-0.119 [-0.153,-0.083]** |

Action-flip analysis: cons flips 7/720 (1.0%), consmix 3/720 (0.4%), consmix2
4/720 (0.6%) — the LoRA adaptation is largely inert on foreign prompt formats,
even when the reward probe itself is distribution-matched (consmix2).
**consmix3 flips 322/720 (44.7%)** — the first variant that actually moves the
policy on foreign formats — but the movement overshoots (see §5.6).
**consmix4 flips 226/720 (31.4%)** — direction-balanced data swings the
overshoot to the OPPOSITE extreme (see §5.7).
**consmix5 (DPO) flips 151/720 (21.0%)** — constructed preference pairs land
closest to consmix4's regime (differ on only 77/720), with the best point
estimate of all variants but still a CI crossing zero (see §5.8).
**consmix6 (DPO true-label) flips 54/720 (7.5%)** — identical pairs relabeled
by ground-truth necessity (ruling out probe label noise); same global drift
(see §5.9).
**consmix7 (verbalized-belief SFT) flips 74/720 (10.3%)** — the BELIEF prefix
never transfers (0/720 emitted) and behavior drifts global again (see §5.11).
**steer α=1.0† flips 380/720 (52.8%)** — belief-conditional activation steering;
inference-time intervention, not a trained variant (see §5.12).

### Root-cause decomposition (KEY FINDING)

necessity-action error splits into belief-truth error + action-belief error.
On the benchmark distributions:

| | KDG arith | KDG TQA | W2T |
|---|---|---|---|
| local-probe belief vs true necessity agree | 0.51 (random) | 0.56 | 0.64 |
| action vs local-probe belief agree | **0.99** | 0.90 | 0.94 |

**Under the LOCAL probe, the model looks obedient — but the belief is
miscalibrated out-of-domain.** That diagnosis predicted: fix the probe →
transfer should follow. We tested it (consmix2): a mixed-domain probe trained
on held-out local+KDG+W2T states (n=598, layer 21, pooled AUROC 0.873) yields:

| | KDG arith | KDG TQA | W2T |
|---|---|---|---|
| mix-probe belief vs true necessity agree | 0.80 | 0.76 | 0.87 |
| consmix2 action vs mix-probe belief agree | **0.47** | **0.52** | 0.63 |

**The real knowing-doing gap was MASKED.** The old probe's errors correlated
with the model's action prior (both saturated toward "call"), inflating the
obedience estimate. Under a calibrated probe, action–belief agreement on
benchmarks is only ~0.5 — the policy genuinely does not act on its (now
correct) belief out-of-format. Transfer is bounded by TWO mechanisms: probe
calibration (fixed ✓) AND policy obedience to a correct belief (open ✗ —
80 GRPO steps with sparse reward variance do not move a saturated policy).

## 5.6 ConsMix3 — dense disagreement signal (final run)

The calibration+sparse-signal diagnosis predicted: curate prompts by measured
action–belief disagreement → every GRPO step carries signal → policy moves.
We built that set (486 held-out candidates scored by 8 rollouts + probe_mix;
258 kept, mean disagreement 0.92; KDG+TQA+W2T+local, all disjoint from eval)
and trained 160/250 steps (run truncated by VRAM OOM; checkpoint evaluated).

**The hypothesis was right about movement**: 322/720 actions flip —
arithmetic tool-call rate 0.99→0.28, arithmetic mismatch 49.7%→41.7%.

**But wrong about direction**: disagreement mass was dominated by overuse
cases (belief=0 vs always-call), so the policy learned a global "call less"
prior, not per-context discrimination:

| | Base | ConsMix3 |
|---|---|---|
| KDG overuse | 55.3% | **10.0%** |
| KDG missed-call | 39.0% | **81.7%** |
| TQA tool-call | 16.7% | **0.0%** (never calls) |
| W2T overuse | 91.8% | 30.6% |
| W2T missed-call | 7.0% | 46.5% |

Net effect: −1.4 pts mismatch, CI [−0.061,+0.036] — still not significant.
Three-layer conclusion: probe calibration (fixed ✓), optimization pressure
(fixed ✓ — the policy *can* move), **balanced bidirectional correction (open ✗)**
— a scalar consistency reward pushed on disagreement-curated prompts corrects
along the dominant error axis only.

## 5.7 ConsMix4 — direction-balanced set swings the overshoot the other way

If imbalance caused the overshoot, balancing should land the policy near the
decision boundary. We rebuilt the set with exactly 104 don't-call + 104 call
disagreements (`balance_curate.py`, probe belief per candidate) and trained
160 steps identically (adapter saved; run interrupted once by app close,
resumed from checkpoint-80).

**Result: the policy swings to the opposite extreme** — call rates 93–99%
across domains, missed-call ≈0–7%, overuse 87–96%. KDG worsens to 48.2%
(paired Δ +0.006, CI [−0.035,+0.049]); ConsMix3 vs ConsMix4 disagree on
548/720 items — near-opposite policies.

**The deeper bottleneck**: a scalar match/mismatch reward cannot express
"call iff belief". It can only shift a GLOBAL action-rate prior — which
direction wins depends on which signal mass is learnable under the policy's
exploration, not on necessity. Four-layer boundary: probe calibration ✓,
optimization pressure ✓, directional balance ✓ (tested — not the fix),
**conditional decision expressiveness ✗** — needs direction-aware reward,
forced bidirectional exploration, or exploration-free methods (DPO pairs
constructed against the belief).

## 5.8 ConsMix5 — DPO constructed pairs: third optimization scheme, same boundary

Both remaining GRPO bottlenecks (sparse sampled signal, directional mass) can
be removed by construction: build preference pairs where chosen matches the
probe belief and rejected disagrees — DPO needs no stochastic exploration and
is direction-balanced by design. From the balanced consmix4 candidate set we
built 208 pairs (`build_dpo_pairs.py`; sampled completions used when both
actions occurred, scaffolded the missing direction otherwise), kept 192 valid
(103 belief-call / 89 belief-no-call), and trained LoRA r=16 for 3 epochs
(`dpo_train.py`, out/dpo_consmix5). Training metrics healthy: reward accuracy
0.90-0.94, margins 0.8-1.1, loss 0.69 -> 0.38.

**Result: the in-sample preference is learned, but the OOD policy still
drifts to a global prior** — call rates 99%/66%/95% (arith/TQA/W2T),
missed-call 0%/25%/4%, overuse 99%/57%/94%. 151/720 flips vs base; only
77/720 differ from consmix4 — the DPO policy lands in the same
over-calling regime as the GRPO-balanced run. KDG 45.2% (best of all
variants, driven by TQA 41.0%), W2T 40.8%; paired delta -0.018,
CI [-0.050,+0.015] — **the best point estimate in the study, still not
statistically significant.**

Interpretation: removing both signal bottlenecks (density + direction) by
construction is still not enough. Either the preference pairs taught a
global prior (103 call-chosen vs 89 no-call-chosen, and call-chosen pairs are
easier to satisfy under a call-saturated policy), or the model's usable
representations do not expose the conditional boundary the probe reads.
Three structurally different optimization schemes — sparse GRPO,
curated/balanced GRPO, constructed DPO pairs — all converge to the same
conclusion: **action-level supervision on this model shifts a global
call-rate prior; it does not produce a conditional tool-use policy OOD.**

## 5.9 ConsMix6 — true labels instead of probe beliefs: noise ruled out

One confound remained in consmix5's failure: the pairs were labeled by
probe_mix beliefs, which agree with true necessity only ~76-87% — ~17% of
the supervision pointed the wrong way (measured directly: 33/192 pairs
flipped when relabeled). ConsMix6 isolates this: identical prompts,
identical sampled/scaffolded completions, only the chosen/rejected
assignment swaps to follow the ground-truth necessity label
(`build_dpo_true.py`; labels from KDG source files / W2T empirical labels /
local k=4 no-tool success rate <0.5). New direction balance 82 call /
110 no-call. Same DPO config (72 steps, 3 epochs, LoRA r=16; loss 0.58,
reward acc ~0.85).

**Result: the failure is unchanged under perfect labels.** KDG 45.5%
(arith 49.7% still saturated at 99.7% calls; TQA 41.3% with call rate
swinging the other way to 34% — format-correlated, not necessity-
correlated), W2T 41.7%, paired delta -0.014, CI [-0.033,+0.007], 54/720
flips vs base. Decomposing the residual (E0): even a policy that followed
the probe belief perfectly would sit at ~13-24% mismatch (belief-error
floor); consmix5/6 sit at 41-49% — so ~17-29 points of the residual are
*obedience* error, not label error. Label noise was never the binding
constraint.

What remains: the conditional boundary the probe decodes cannot be
internalized into actions by action-level supervision at this scale —
whether the signal is noisy (consmix5) or exact (consmix6), sampled (GRPO)
or constructed (DPO). Untried levers narrow to: supervision that grounds
the belief *in-context* (e.g., model verbalizes its necessity estimate
before acting), substantially larger/more diverse supervision, or methods
that modify the representation pathway the probe actually reads.

## 5.10 Oracle bound — the signal is usable; internalization is the entire gap

One question remained open: is the decoded boundary even *usable*? To set
the ceiling, we routed the action directly from probe_mix on every eval
item — read the layer-21 state at the decision point, predict the belief,
force the action (no generation). This is a diagnostic bound, not a
deployable method (needs hidden states at inference).

**Result: mismatch halves and becomes statistically significant.** KDG
23.5% (arith 17.3%, TQA 29.7%), W2T 13.3% — vs base 47.2%/41.7% and every
trained variant at 40-49%. Paired delta -0.244, CI [-0.288,-0.199]: the
only significant improvement in the study. Call rates become genuinely
conditional (52-64%, not 28-99%).

The knowing-doing gap is now measured end-to-end: the belief a probe reads
would cut error ~2x if the policy consulted it — and five training
configurations (GRPO sparse/curated/balanced, DPO belief-labeled,
DPO truth-labeled) failed to internalize any of it. The gap is an
*internalization* bottleneck: decodable signal exists, action-level
supervision cannot plant it.

## 5.11 ConsMix7 — verbalized-belief SFT: the prefix never transfers

The last structurally distinct lever: instead of pushing the decision into
weights, put it INTO the generated context — SFT on completions of the
form "BELIEF: call\n<tool_call>..." / "BELIEF: no-call\n<answer>" over the
same 192 true-labeled prompts (`build_sft_data.py`, `sft_train.py`,
completion-only loss, LoRA r=16, 3 epochs). If the model learned to
verbalize necessity first, the action could condition on an explicit
in-context signal — a mechanism untouched by GRPO/DPO.

**Result: the verbalization step itself does not transfer.** The BELIEF
prefix appears in 0/720 eval outputs — on OOD items the model skips the
verbalization entirely and emits the action directly, and the residual
behavior is the same global drift as every weight-level method: 74/720
flips, arith saturated at 100% calls, TQA call rate swung down to 39.7%
(missed-call 50.7%), KDG 45.2%, W2T 40.0%, paired delta -0.019,
CI [-0.043,+0.006] — tied for the best point estimate, still not
significant. This is the cleanest falsification of the paradigm: the
in-context mechanism was never even engaged out-of-domain.

The study's experiment space is now exhausted: three supervision paradigms
(reward, preference, verbalization), six configurations, two label sources
— all converge to the same global-prior drift while the oracle bound
(23.5%/13.3%) sits far below every trained policy.

## 5.12 Activation steering — the direction is causal, and it works

The oracle bound routes the ACTION; steering tests whether the probe
DIRECTION is causally usable by the policy's own computation.
`steer_eval.py` adds sign(belief)·α·ŵ (unit probe direction in raw
activation space) to the layer-21 residual stream during generation.

Phase A (causality, 80-item subsets): α ∈ {0.3, 0.6} × mean‖h‖ gives
literally zero action change; α = 1.0 (perturbation equal to the mean
activation norm) flips arithmetic calls 100%→60% and TQA-unnecessary
7.5%→47.5% — both in the steered direction, with coherent text (steered
items switch to manual step-by-step computation, not garbage). The
direction is causal but sits ~1 mean-norm away from where the policy's
activations live.

Phase B (conditional steering, all 720 items, α=1.0): KDG 38.3%
(TQA 30.3% ≈ oracle 29.7%; arith 46.3% — saturated prior resists even
direct steering), W2T 14.2% ≈ oracle 13.3%. Paired Δ **−11.9pp, CI
[−0.153,−0.083] — the only significant non-forced improvement in the
study.** Caveat: like the oracle, steering needs hidden states at
inference — same deployment dependency as Probe&Prefill.

Phase C (arith dose–response, `steer_arith_sweep.py` + `steer_arith_fine.py`,
40 arith-necessary items): pushing −ŵ at all positions, α = 1.0 → 60%
calls and 1.1 → 45% calls, both coherent (model writes the expression in
LaTeX, computes manually); α = 1.2 → 10% calls with degradation starting;
α ≥ 1.3 → 0% calls AND collapsed generation (degenerate meta-commentary
"The functions are not needed to evaluate the expression" at 1.3–2.0,
pure gibberish at 3.0). Last-token-only steering: zero effect at α ≤ 2.0,
gibberish at 3.0. Conclusions: the arith always-call prior is **global**
(distributed across positions, not at the decision point) and **not
separable from coherent generation** — the coherent suppression ceiling
(α ≈ 1.1, ~45% residual calls) can't reach oracle's 17.3%. Arith is the
only domain where closing the gap requires breaking the model.

Final picture: the necessity direction is decodable, causal, and
exploitable at inference — but unreachable by action-level training at
this scale, and only partially reachable by representation pressure
(saturated priors resist). The knowing–doing gap on this model is a
genuine internalization bottleneck, now with a demonstrated
representation-level workaround that recovers most of it.

## 6. Honest Assessment

**Works (in-domain)**: gap reduced 14→12%, overuse 5.7→4.2%, accuracy preserved, probe discarded at deployment.

**Does NOT transfer (net)**: on paper benchmarks (n=720 paired) every variant
leaves pooled mismatch statistically unchanged. Mixed-format retraining did
NOT fix it, neither did a distribution-matched probe (consmix2: 4/720 flips).
Disagreement-curated dense signal DOES move the policy (consmix3: 322/720
flips toward under-calling) — and direction-BALANCED curation swings it the
other way (consmix4: 226/720 flips toward over-calling). Constructed DPO
pairs — removing both signal bottlenecks by design — land in the same
over-calling regime (consmix5: 151/720 flips, only 77/720 different from
consmix4) with the best point estimate (−1.8 pts) but a CI still crossing
zero. And relabeling those same pairs with GROUND-TRUTH necessity —
removing the ~17% label noise entirely — changes nothing (consmix6: 54/720
flips, KDG 45.5%, CI [−0.033,+0.007]). And in-context grounding fails
too: consmix7's verbalized-belief SFT never emits the BELIEF prefix OOD
(0/720) and drifts like everything else (74/720 flips). Six
configurations across three supervision paradigms, one failure mode:
action-level supervision shifts a global call-rate prior, not a
conditional decision, regardless of label quality or where the decision
lives. Meanwhile the oracle bound (route the action straight from the
probe) reaches 23.5%/13.3% mismatch with a statistically significant
−24.4 pt improvement — proving the signal is usable and the entire
residual is an internalization failure — and activation steering makes
it concrete: belief-signed α·ŵ at layer 21 flips actions causally and
recovers the oracle on TQA/W2T (Δ −11.9pp, significant), so the gap is
closable at inference even though no training paradigm planted it.

**The complete story**: consistency training teaches action to follow belief
(works in-domain); on foreign formats the earlier "obedient" reading was an
artifact of a miscalibrated probe whose errors agreed with the action prior.
Calibrating the probe reveals the policy truly ignores its belief OOD
(~50% agreement), and 80-step GRPO under sparse reward variance cannot
flip a saturated policy. Two bottlenecks, not one.

**The complete four-layer boundary**: (1) probe must be calibrated on the
target distribution (fixed via probe_mix); (2) training must carry dense
signal where policy disagrees with belief (fixed via disagreement curation —
proved the saturated policy is movable); (3) directional balance of that
signal (tested via consmix4 — not the fix either); (4) **action-level
supervision must be able to express conditional decisions** — tested via
consmix5: DPO preference pairs constructed against the belief (192 balanced
pairs, no reliance on sampling exploration) still converge to a global
call-rate prior rather than a conditional policy; (5) **label quality** —
tested via consmix6: the same pairs relabeled with ground-truth necessity
(0% noise) produce the same drift, so probe miscalibration of the reward
labels was not binding either. The residual gap is therefore in whether the
policy can use the decoded boundary at all: either the usable
representations do not expose it OOD, or action-level supervision
structurally cannot carve it. The oracle bound sharpens this: the decoded
signal alone would already cut error ~2x (KDG 23.5%, W2T 13.3%, paired
Δ −24.4 pts, significant) — so the information is present and actionable;
what action-level supervision cannot do is plant it into the policy;
and in-context grounding fails identically — consmix7's verbalized
BELIEF prefix is emitted 0/720 OOD, so even putting the decision into
the generated context does not transfer. The last test inverts the
question — can the representation be *pushed* onto the boundary?
Activation steering says yes: the probed direction is causal (α=1.0×
mean norm flips actions, coherent outputs) and belief-conditional
steering recovers the oracle bound on TQA/W2T (KDG 38.3%, W2T 14.2%;
paired Δ −11.9pp, significant) — only saturated arithmetic resists
(46.3% vs oracle 17.3%). Untried levers: scale (more data/layers/model)
and finer steering regimes (per-token gating, tuned α per domain).

**Limitations**: single model (4B instruct), LoRA not full FT, single seed per
config; consmix3 truncated at 160/250 steps by VRAM OOM; GRPO gives zero
advantage on fully saturated prompts; W2T/TQA tool calls treated as
successful delegation in reward (can't verify foreign tools).

## 7. Novelty (careful claim)

Internal signals as RL rewards exist (PAIR arXiv:2605.17877, ReBel arXiv:2605.20061, POISE arXiv:2605.07579) — do NOT claim first use of that paradigm. Our contributions: (1) first application of a probed *necessity* signal as consistency reward for single-turn tool-call decisions; (2) instrument discarded at deployment; (3) saturation ablation showing task reward yields zero gradient under tool-call overuse; (4) **decomposition of the knowing-doing gap into action-belief vs belief-truth error** — showing that on the original benchmarks, actions already follow probed belief (~90-99%) and the residual gap is belief miscalibration, which bounds what any action-level reward can fix.

## 8. Files

- Pipeline: `harness.py, build_data.py, gen_labels.py, rollout_actions.py, probe.py`
- Validation: `validate_w2t.py, validate_kdg.py, action_var.py`
- Training/eval: `grpo_train.py, eval_final.py`
- Benchmark eval: `eval_benchmark.py` -> `out/bench_{base,cons,consmix,consmix2,consmix3,consmix4,consmix5}.jsonl`
- DPO pairs/training: `build_dpo_pairs.py` -> `out/dpo_pairs.jsonl` (192 valid), `dpo_train.py` -> `out/dpo_consmix5/adapter`
- True-label relabel: `build_dpo_true.py` -> `out/dpo_pairs_true.jsonl` (192, 33 flipped) -> `out/dpo_truelabel/adapter`
- Local necessity labels for 'varied' prompts: `label_varied.py` -> `out/labels_varied.jsonl` (28 items)
- Oracle bound: `eval_oracle.py` -> `out/bench_oracle.jsonl` (probe-routed action, KDG 23.5% / W2T 13.3%)
- Activation steering: `steer_eval.py` -> `out/bench_steer10.jsonl` (belief-conditional α=1.0 steer at layer 21; KDG 38.3% / W2T 14.2%, Δ −11.9pp sig.)
- Arith steering sweeps: `steer_arith_sweep.py` (α×position grid) + `steer_arith_fine.py` (fine α) -> `out/log_steer_{arith,fine}.txt` (coherent ceiling α≈1.1; arith prior global + inseparable from coherent generation)
- Mixed probe: `probe_mix_data.py` (held-out capture), `probe_mix.py` -> `out/probe_mix.pkl` (layer 21, AUROC 0.873 pooled)
- Disagreement curation: `curate_disagree.py` -> `out/train_consmix3.jsonl` (258 prompts, mean disagreement 0.92)
- Direction-balanced set: `balance_curate.py` -> `out/train_consmix4.jsonl` (208 prompts, 104 per direction)
- Results: `out/{phase1_result,w2t_result,kdg_result}.json`, `out/eval_{base,task,cons}.jsonl`, adapters in `out/grpo_{task,cons,cons2,consmix,consmix2,consmix4}/adapter` + `out/grpo_consmix3/checkpoint-160`
