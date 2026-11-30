"""Representation consistency training — align the action write-direction at
layer 35 with the belief direction at layer 21, instead of supervising output
tokens alone.

loss = CE(completion) [anchor]  +  lam * (1 - tanh(zb)*tanh(za)) [consistency]

zb = z-scored probe belief score at layer 21 (fixed probe_mix direction)
za = z-scored action score = logit(<tool_call>) - max logit of any other token
     at the final prompt position (the decision point)

z-scores are calibrated once on the base model before training.
"""
import argparse
import json
import pickle
import random

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

import harness as H

p = argparse.ArgumentParser()
p.add_argument("--data", default="out/sft_pairs.jsonl")
p.add_argument("--tag", default="repr1")
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--lam", type=float, default=1.0, help="consistency loss weight")
p.add_argument("--seed", type=int, default=123)
args = p.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)

rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
# strip the BELIEF: prefix so the completion starts at the actual action
for r in rows:
    if r["completion"].startswith("BELIEF:"):
        r["completion"] = r["completion"].split("\n", 1)[1]
print(f"{len(rows)} examples (nec=1: {sum(r['nec'] for r in rows)})")

model, tok = H.load_model()
model.config.use_cache = False

probe = pickle.load(open("out/probe_mix.pkl", "rb"))
LAYER_B = probe["layer"]            # 21
LAYER_A = 35                        # decision write layer
w = probe["clf"].coef_[0] / probe["scaler"].scale_
c = float(probe["clf"].intercept_[0] - np.sum(probe["clf"].coef_[0] * probe["scaler"].mean_ / probe["scaler"].scale_))
w_t = torch.tensor(w, dtype=torch.float32, device="cuda")
print(f"belief probe layer {LAYER_B}, action layer {LAYER_A}")

tc_id = tok.convert_tokens_to_ids("<tool_call>")
im_end = tok.convert_tokens_to_ids("<|im_end|>")

def encode(row):
    full = row["prompt"] + row["completion"] + "<|im_end|>"
    ids_prompt = tok(row["prompt"], add_special_tokens=False)["input_ids"]
    ids_full = tok(full, add_special_tokens=False)["input_ids"]
    return ids_prompt, ids_full

data = [encode(r) for r in rows]
mlen = max(len(f) for _, f in data)
print(f"max seq len {mlen}")

# ---- calibrate z-scores on base model (no lora yet) ----
print("calibrating...")
bs_, as_ = [], []
with torch.no_grad():
    for ids_prompt, _ in data[:80]:
        x = torch.tensor([ids_prompt], device="cuda")
        out = model(x, output_hidden_states=True)
        h_b = out.hidden_states[LAYER_B][0, -1].float()
        b = float(h_b @ w_t + c)
        h35 = out.hidden_states[LAYER_A][0, -1].float()
        normed = model.model.norm(h35.unsqueeze(0))[0]
        logits = model.lm_head(normed.to(torch.bfloat16)).float()
        lt = logits[tc_id].clone()
        logits[tc_id] = -1e9
        a = float(lt - logits.max())
        bs_.append(b); as_.append(a)
mb, sb = float(np.mean(bs_)), float(np.std(bs_) + 1e-9)
ma, sa = float(np.mean(as_)), float(np.std(as_) + 1e-9)
print(f"belief z: mean {mb:.2f} std {sb:.2f} | action z: mean {ma:.2f} std {sa:.2f}")
NORM = model.model.norm
HEAD = model.lm_head

# ---- lora ----
peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, peft_cfg)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.train()
opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)

steps_per_epoch = len(data) // args.accum
total_steps = int(steps_per_epoch * args.epochs)
print(f"{total_steps} opt steps")
order = list(range(len(data)))
step = 0
losses = []
done = False
for ep in range(int(np.ceil(args.epochs))):
    random.shuffle(order)
    acc_loss = acc_ce = acc_cons = 0.0
    for j, idx in enumerate(order):
        ids_prompt, ids_full = data[idx]
        x = torch.tensor([ids_full], device="cuda")
        plen = len(ids_prompt)
        out = model(x, output_hidden_states=True)
        logits = out.logits[0]
        # CE on completion tokens
        tgt = x[0, plen:]
        pred = logits[plen - 1:-1]
        ce = F.cross_entropy(pred.float(), tgt)
        # consistency at decision position (last prompt token)
        dpos = plen - 1
        h_b = out.hidden_states[LAYER_B][0, dpos].float()
        b = (h_b @ w_t + c - mb) / sb
        h35 = out.hidden_states[LAYER_A][0, dpos].float()
        normed = NORM(h35.unsqueeze(0))[0]
        dl = HEAD(normed.to(torch.bfloat16)).float()
        lt = dl[tc_id].clone()
        mask = torch.ones_like(dl, dtype=torch.bool)
        mask[tc_id] = False
        a = ((lt - dl[mask].max()) - ma) / sa
        cons = 1.0 - torch.tanh(b) * torch.tanh(a)
        loss = (ce + args.lam * cons) / args.accum
        loss.backward()
        acc_loss += float(loss); acc_ce += float(ce) / args.accum; acc_cons += float(cons) / args.accum
        if (j + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
            opt.step(); opt.zero_grad()
            step += 1
            losses.append({"step": step, "loss": acc_loss, "ce": acc_ce, "cons": acc_cons})
            if step % 2 == 0 or step == 1:
                print(f"step {step}/{total_steps} loss {acc_loss:.3f} ce {acc_ce:.3f} cons {acc_cons:.3f}", flush=True)
            acc_loss = acc_ce = acc_cons = 0.0
            if step >= total_steps:
                done = True
                break
    if done:
        break

model.save_pretrained(f"out/repr_{args.tag}/adapter")
json.dump(losses, open(f"out/repr_{args.tag}_log.json", "w"), indent=2)
print("saved adapter ->", f"out/repr_{args.tag}/adapter")
