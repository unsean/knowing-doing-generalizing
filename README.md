# Knowing, Doing, and Generalizing

Code and artifacts for the paper:

> **Knowing, Doing, and Generalizing: Internal Belief Consistency Rewards Improve In-Domain Tool-Use Decisions but Do Not Transfer Across Prompt Distributions**

We investigate whether reinforcement learning (GRPO) with an internal belief consistency reward — agreement between a policy's emitted tool-use action and a frozen hidden-state probe's necessity belief — can close the *knowing–doing gap* [Cheng et al., arXiv:2605.14038; Sun et al., arXiv:2605.09252] in Qwen3-4B-Instruct-2507 on consumer hardware, with the probe discarded at deployment.

## Findings

- **Knowing**: tool necessity is linearly decodable from hidden states (AUROC 0.990 in-domain, 0.873 pooled cross-distribution).
- **Doing**: consistency reward improves in-domain decisions (mismatch 14%→12%, overuse 5.7%→4.2%) while task-only reward yields zero gradient under tool-call saturation.
- **Generalizing**: the learned behavior does not transfer (paired Δ ≈ 0, n = 720) — and the diagnosis survives a six-configuration falsification chain across three supervision paradigms (GRPO reward, constructed DPO pairs, verbalized-belief SFT): signal density, directional balance, optimizer class, and label noise are all ruled out. Every variant converges to a shifted global call-rate prior, never a conditional decision.
- **Oracle bound**: routing actions directly from the calibrated probe at inference halves the error (KDG 23.5%, W2T 13.3%; paired Δ −24.4pp) — the decoded boundary is *usable*, so the residual gap is entirely an **internalization bottleneck**, not an instrument or data failure.
- **Activation steering (positive result)**: the probed direction is *causal* — a mean-norm push along ŵ at layer 21 flips actions in the steered direction (sub-mean-norm pushes do nothing). Belief-conditional steering recovers the oracle on TruthfulQA and When2Tool (KDG 38.3%, W2T 14.2%; paired Δ −11.9pp, the study's only significant non-forced improvement) — only the saturated arithmetic prior resists.
- **Arith dose-response (the limit)**: on the saturated arithmetic prior, all-position steering suppresses calls only to 45% at α = 1.1 (coherent ceiling); α ≥ 1.2 degrades and α ≥ 1.3 collapses generation, while last-token steering has zero effect below α = 3.0. The prior is *global* — distributed across the contextualized representation, not at the decision token — and inseparable from coherent generation.

## Structure

```
research/            # all code
  harness.py         # model loading, tools, prompting, generation
  build_data.py      # local dataset construction
  gen_labels.py      # empirical necessity labeling (model-adaptive)
  rollout_actions.py # hidden-state capture + action rollouts
  probe.py           # per-layer probe training, AUROC
  probe_mix.py       # mixed-domain (calibrated) probe
  grpo_train.py      # GRPO training (task / consistency / mixed-format)
  curate_disagree.py # disagreement-curated prompts (consmix3)
  balance_curate.py  # direction-balanced prompts (consmix4)
  build_dpo_pairs.py # belief-constructed DPO pairs (consmix5)
  build_dpo_true.py  # ground-truth relabeled pairs (consmix6)
  build_sft_data.py  # BELIEF-prefixed completions (consmix7)
  dpo_train.py       # DPO training
  sft_train.py       # SFT training (completion-only loss)
  eval_final.py      # held-out local evaluation
  eval_benchmark.py  # paired KDG/W2T benchmark evaluation + bootstrap CI
  eval_oracle.py     # probe-routed oracle bound (no training)
  steer_eval.py      # activation steering along probe direction
  make_figures.py    # paper figures from bench records
  out/               # adapters, probes, eval records, figures (*.npz not tracked)
  PAPER.md           # paper draft (kept private)
  paper.tex          # IEEE conference version (kept private)
  REPORT.md          # technical report
  RUNBOOK.md         # reproduction commands
```

## Setup

- Qwen3-4B-Instruct-2507, 4-bit NF4 (bitsandbytes), LoRA r=16 via PEFT, GRPO via TRL
- Single consumer GPU (RTX 4070 Laptop, 8 GB VRAM)
- See `research/RUNBOOK.md` for full reproduction commands.
