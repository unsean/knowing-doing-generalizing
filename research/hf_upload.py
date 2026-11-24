"""Upload all research artifacts to Hugging Face Hub.

Structure pushed to the model repo:
  adapters/<run>/        LoRA adapters (PEFT-format; checkpoint-* excluded)
  probe/                 probe.pkl, probe_mix.pkl
  eval/                  bench_*.jsonl per-item eval records
  figures/               fig-*.pdf/png
  data/                  training/eval jsonl (pairs, labels, w2t records)
  states/                hidden-state tensors (*.npz)
  code/                  all pipeline scripts + RUNBOOK.md
  docs/                  REPORT.md, README.md
  logs/                  training/eval logs
  README.md (root)       model card
Excluded: checkpoint-*/ optimizer states, refs/ (cloned external repos),
PAPER.md/paper.tex (kept private), __pycache__, .ipynb.
"""
import os, glob, shutil, tempfile
from huggingface_hub import HfApi

REPO = "vweixin/knowing-doing-generalizing"
api = HfApi()
api.create_repo(REPO, repo_type="model", exist_ok=True)
print(f"repo: {REPO}")

OUT = "out"

def up(local, remote):
    print(f"  {local} -> {remote}", flush=True)
    api.upload_folder(folder_path=local, path_in_repo=remote, repo_id=REPO)

# --- adapters (only the adapter/ subdir, no checkpoints) ---
for run in sorted(os.listdir(OUT)):
    ad = os.path.join(OUT, run, "adapter")
    if os.path.isdir(ad):
        up(ad, f"adapters/{run}")

# --- probes, states, eval, data, figures, logs ---
for p in ["probe", "eval", "figures", "data", "states", "logs"]:
    os.makedirs(f".hf_stage/{p}", exist_ok=True)
for f in glob.glob("out/*.pkl"):
    shutil.copy(f, ".hf_stage/probe/")
for f in glob.glob("out/bench_*.jsonl") + glob.glob("out/w2t_records.jsonl") \
        + glob.glob("out/probe_extra_records.jsonl") + glob.glob("out/labels*.jsonl") \
        + glob.glob("out/phase*_result.json"):
    shutil.copy(f, ".hf_stage/eval/")
for f in glob.glob("out/fig-*"):
    shutil.copy(f, ".hf_stage/figures/")
for f in glob.glob("out/train_*.jsonl") + glob.glob("out/dpo_pairs*.jsonl") \
        + glob.glob("out/sft_pairs.jsonl") + glob.glob("out/items.jsonl") \
        + glob.glob("out/eval_items.jsonl") + glob.glob("out/actions*.jsonl"):
    shutil.copy(f, ".hf_stage/data/")
for f in glob.glob("out/*.npz"):
    shutil.copy(f, ".hf_stage/states/")
for f in glob.glob("out/log_*.txt"):
    shutil.copy(f, ".hf_stage/logs/")

os.makedirs(".hf_stage/code", exist_ok=True)
for f in glob.glob("*.py") + ["RUNBOOK.md"]:
    if os.path.basename(f) != "hf_upload.py":
        shutil.copy(f, ".hf_stage/code/")
os.makedirs(".hf_stage/docs", exist_ok=True)
shutil.copy("REPORT.md", ".hf_stage/docs/")
shutil.copy("../README.md", ".hf_stage/docs/")

for p in ["probe", "eval", "figures", "data", "states", "logs", "code", "docs"]:
    up(f".hf_stage/{p}", p)

# --- model card ---
card = """---
license: mit
base_model: Qwen/Qwen3-4B-Instruct-2507
tags: [lora, tool-use, hidden-state-probe, knowing-doing-gap, peft]
---
# Knowing, Doing, and Generalizing — artifacts

Artifacts for the study: *"Internal Belief Consistency Rewards Improve
In-Domain Tool-Use Decisions but Do Not Transfer Across Prompt
Distributions"* on Qwen3-4B-Instruct-2507.

## Contents
- `adapters/` — all trained LoRA variants (grpo_* = consistency-reward
  GRPO; dpo_* = constructed preference pairs; sft_consmix7 =
  verbalized-belief SFT). Load with `PeftModel.from_pretrained(base,
  "<repo>/adapters/<name>")` after downloading the subfolder.
- `probe/` — linear necessity probes (local + mixed-domain `probe_mix`,
  layer 21, logistic regression over last-prompt-token hidden states).
- `eval/` — paired benchmark records (720 items: KDG 600 + When2Tool 120)
  `bench_*.jsonl` for base, every trained variant, oracle, steering.
- `data/` — training prompts/pairs/labels for every variant.
- `states/` — hidden-state tensors used to train the probes.
- `code/` + `docs/RUNBOOK.md` — full reproduction pipeline.
- `figures/` — paper figures.

## Headline result
Six training configurations across three supervision paradigms converge
to global call-rate drift (no conditional transfer); a probe-routed
oracle halves error (−24.4pp) and belief-conditional activation steering
recovers it on 2/3 domains (−11.9pp, significant). See `docs/REPORT.md`.

GitHub: https://github.com/unsean/knowing-doing-generalizing
"""
open(".hf_stage/README.md", "w", encoding="utf-8").write(card)
api.upload_file(path_or_fileobj=".hf_stage/README.md",
                path_in_repo="README.md", repo_id=REPO)

shutil.rmtree(".hf_stage")
print("DONE ->", f"https://huggingface.co/{REPO}")
