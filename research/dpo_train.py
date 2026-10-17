"""DPO on constructed action-belief pairs (consmix5).

The structural fix for the scalar-reward bottleneck: instead of a scalar
consistency term inside GRPO (which can only shift a global call-rate
prior), DPO directly prefers belief-consistent over belief-violating
completions on the SAME prompt. No exploration dependency: the pair is
constructed, not sampled. Both directions are structurally balanced.

Probe is NOT used here at all — pairs were already built against probe_mix
beliefs in build_dpo_pairs.py. Probe remains a training-time instrument.
"""
import argparse
import json

import torch
from datasets import Dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

import harness as H

p = argparse.ArgumentParser()
p.add_argument("--pairs", default="out/dpo_pairs.jsonl")
p.add_argument("--tag", default="dpo")
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--beta", type=float, default=0.1)
p.add_argument("--lr", type=float, default=5e-6)
p.add_argument("--bs", type=int, default=2)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--seed", type=int, default=123)
args = p.parse_args()

rows = [json.loads(l) for l in open(args.pairs, encoding="utf-8")]
print(f"{len(rows)} pairs "
      f"(bel=1: {sum(r['bel'] for r in rows)}, "
      f"fmt: {dict(__import__('collections').Counter(r['fmt'] for r in rows))})")

ds = Dataset.from_list([
    {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
    for r in rows
])

model, tok = H.load_model()

peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")

cfg = DPOConfig(
    output_dir=f"out/dpo_{args.tag}",
    learning_rate=args.lr,
    beta=args.beta,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.bs,
    gradient_accumulation_steps=args.accum,
    max_length=1400,
    truncation_mode="keep_start",
    gradient_checkpointing=True,
    bf16=True,
    logging_steps=4,
    save_steps=40,
    save_strategy="steps",
    seed=args.seed,
    report_to=[],
    remove_unused_columns=False,
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,            # ref = adapter-disabled policy (peft) -> saves VRAM
    args=cfg,
    train_dataset=ds,
    processing_class=tok,
    peft_config=peft_cfg,
)
trainer.train()
trainer.save_model(f"out/dpo_{args.tag}/adapter")
print("saved adapter ->", f"out/dpo_{args.tag}/adapter")
