"""Verbalized-belief SFT (consmix7) — teach the model to state its
necessity belief as text, then act on it.

Unlike GRPO/DPO (decision lives in weights -> global prior drift), SFT on
"BELIEF: x\n<action>" puts the decision INTO the generated context. Loss
is computed on the completion only (prompt tokens masked).
"""
import argparse
import json

from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

import harness as H

p = argparse.ArgumentParser()
p.add_argument("--data", default="out/sft_pairs.jsonl")
p.add_argument("--tag", default="sft")
p.add_argument("--epochs", type=float, default=3.0)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--bs", type=int, default=2)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--seed", type=int, default=123)
args = p.parse_args()

rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
print(f"{len(rows)} examples "
      f"(nec=1: {sum(r['nec'] for r in rows)})")
ds = Dataset.from_list([
    {"prompt": r["prompt"], "completion": r["completion"]} for r in rows])

model, tok = H.load_model()
peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")

cfg = SFTConfig(
    output_dir=f"out/sft_{args.tag}",
    learning_rate=args.lr,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.bs,
    gradient_accumulation_steps=args.accum,
    max_length=1400,
    completion_only_loss=True,
    gradient_checkpointing=True,
    bf16=True,
    logging_steps=4,
    save_strategy="no",
    seed=args.seed,
    report_to=[],
    remove_unused_columns=False,
)

trainer = SFTTrainer(
    model=model,
    args=cfg,
    train_dataset=ds,
    processing_class=tok,
    peft_config=peft_cfg,
)
trainer.train()
trainer.save_model(f"out/sft_{args.tag}/adapter")
print("saved adapter ->", f"out/sft_{args.tag}/adapter")
