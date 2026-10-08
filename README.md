# Knowing, Doing, and Generalizing

Code and artifacts for the paper:

> **Knowing, Doing, and Generalizing: Internal Belief Consistency Rewards Improve In-Domain Tool-Use Decisions but Do Not Transfer Across Prompt Distributions**

We investigate whether reinforcement learning (GRPO) with an internal belief consistency reward — agreement between a policy's emitted tool-use action and a frozen hidden-state probe's necessity belief — can close the *knowing–doing gap* [Cheng et al., arXiv:2605.14038; Sun et al., arXiv:2605.09252] in Qwen3-4B-Instruct-2507 on consumer hardware, with the probe discarded at deployment.

## Findings

- **Knowing**: tool necessity is linearly decodable from hidden states (AUROC 0.990 in-domain).
- **Doing**: consistency reward improves in-domain decisions (mismatch 14%→12%, overuse 5.7%→4.2%) while task-only reward yields zero gradient under tool-call saturation.
- **Generalizing**: the learned behavior does not transfer to the original benchmark distributions (paired Δ ≈ 0, n = 720); decomposition shows benchmark actions already follow probed belief (90–99%) while belief–label agreement is only 51–64% — the bottleneck is probe calibration under distribution shift, not action obedience.

## Structure

```
research/            # all code
  harness.py         # model loading, tools, prompting, generation
  build_data.py      # local dataset construction
  gen_labels.py      # empirical necessity labeling (model-adaptive)
  rollout_actions.py # hidden-state capture + action rollouts
  probe.py           # per-layer probe training, AUROC
  grpo_train.py      # GRPO training (task / consistency / mixed-format)
  eval_final.py      # held-out local evaluation
  eval_benchmark.py  # paired KDG/W2T benchmark evaluation + bootstrap CI
  validate_*.py      # original-paper validation protocols
  out/               # trained adapters, probe, eval records (*.npz not tracked)
  PAPER.md           # paper draft
  REPORT.md          # technical report
  RUNBOOK.md         # reproduction commands
```

## Setup

- Qwen3-4B-Instruct-2507, 4-bit NF4 (bitsandbytes), LoRA r=16 via PEFT, GRPO via TRL
- Single consumer GPU (RTX 4070 Laptop, 8 GB VRAM)
- See `research/RUNBOOK.md` for full reproduction commands.
