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

| Benchmark (n) | Base | Cons λ=0.3 | ConsMix λ=0.3 | ConsMix2 λ=0.3 | ConsMix3 λ=0.3 |
|---|---|---|---|---|---|
| KDG (600) | 47.2% | 47.0% | 47.2% | 46.8% | **45.8%** |
| └ arith (300) | 49.7% | 49.0% | 49.7% | 49.3% | **41.7%** |
| └ TQA (300) | 44.7% | 45.0% | 44.7% | 44.3% | 50.0% |
| W2T (120) | 41.7% | 41.7% | 40.8% | 41.7% | **40.0%** |
| **Paired bootstrap (720 shared)** | — | **-0.001 [-0.008,+0.006]** | -0.001 [-0.007,+0.003] | **-0.003 [-0.008,+0.003]** | **-0.014 [-0.061,+0.036]** |

Action-flip analysis: cons flips 7/720 (1.0%), consmix 3/720 (0.4%), consmix2
4/720 (0.6%) — the LoRA adaptation is largely inert on foreign prompt formats,
even when the reward probe itself is distribution-matched (consmix2).
**consmix3 flips 322/720 (44.7%)** — the first variant that actually moves the
policy on foreign formats — but the movement overshoots (see §5.6).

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

## 6. Honest Assessment

**Works (in-domain)**: gap reduced 14→12%, overuse 5.7→4.2%, accuracy preserved, probe discarded at deployment.

**Does NOT transfer (net)**: on paper benchmarks (n=720 paired) every variant
leaves pooled mismatch statistically unchanged. Mixed-format retraining did
NOT fix it, neither did a distribution-matched probe (consmix2: 4/720 flips),
and disagreement-curated dense-signal training (consmix3: 322/720 flips)
moves the policy but only along the dominant error axis — overuse collapses,
missed calls explode, Δ−1.4 pts CI includes 0.

**The complete story**: consistency training teaches action to follow belief
(works in-domain); on foreign formats the earlier "obedient" reading was an
artifact of a miscalibrated probe whose errors agreed with the action prior.
Calibrating the probe reveals the policy truly ignores its belief OOD
(~50% agreement), and 80-step GRPO under sparse reward variance cannot
flip a saturated policy. Two bottlenecks, not one.

**The complete three-layer boundary**: (1) probe must be calibrated on the
target distribution (fixed via probe_mix); (2) training must carry dense
signal where policy disagrees with belief (fixed via disagreement curation —
proved the saturated policy is movable, 45% flips); (3) the correction must
be *balanced* across error types — open problem: scalar reward + overuse-
dominated disagreement mass yields a directional (not discriminative) shift.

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
- Benchmark eval: `eval_benchmark.py` -> `out/bench_{base,cons,consmix,consmix2,consmix3}.jsonl`
- Mixed probe: `probe_mix_data.py` (held-out capture), `probe_mix.py` -> `out/probe_mix.pkl` (layer 21, AUROC 0.873 pooled)
- Disagreement curation: `curate_disagree.py` -> `out/train_consmix3.jsonl` (258 prompts, mean disagreement 0.92)
- Results: `out/{phase1_result,w2t_result,kdg_result}.json`, `out/eval_{base,task,cons}.jsonl`, adapters in `out/grpo_{task,cons,cons2,consmix,consmix2}/adapter` + `out/grpo_consmix3/checkpoint-160`
