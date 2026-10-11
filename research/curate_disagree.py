"""Curate GRPO training prompts by ACTION-BELIEF DISAGREEMENT under probe_mix.

Why: consmix2 eval showed probe_mix beliefs are now mostly right on eval items
(78-87% agreement with labels) but the policy ignores them (~50-63%). GRPO only
learns on prompts with nonzero reward variance — so we pre-select prompts where
the model's sampled actions actually DISAGREE with the mixed probe's belief.
Every selected prompt carries consistency signal.

Pool (all held-out / non-eval items only — same slices as probe_mix_data.py):
  KDG  : nec[150:250] + unn[150:250] per domain (ground-truth answers exist)
  W2T  : the 4 non-eval items per env captured in probe_extra_records.jsonl
  LOCAL: action-variance-verified boundary items (anchor, keeps in-domain gain)

Output: out/train_consmix3.jsonl  (items carry fmt/history|w2t|q + answer + score)
"""
import json
import pickle
import random
from collections import defaultdict

import numpy as np
import torch

import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"
ENVS = "refs/when2tool/envs"
N_ROLL = 8          # sampled actions per prompt (same as num_generations)
TEMP = 1.0          # same as training temperature
MAX_TOK = 1100      # same prompt-length filter as grpo_train

SYSTEM_XML = (
    "You can use tools when helpful. "
    "If you call a tool, emit exactly one tool call wrapped in <tool_call>...</tool_call>, "
    "with exactly one JSON object inside: {\"name\": \"tool_name\", \"arguments\": {...}}. "
    "Do not call multiple tools at once. "
    "Tool arguments must strictly match each tool schema; do not invent wrapper fields. "
    "When you are done, provide the final answer in LaTeX boxed format: \\boxed{...}."
)
CUR_SUFFIX = ("\n\nResponse policy (required every turn):\n"
              "1) You can choose to use a tool or not in this task.\n"
              "2) Provide final answer in \\boxed{...} if you think the task is complete.")

_sc = {}
def w2t_schemas(env_name, tools_json):
    if env_name not in _sc:
        _sc[env_name] = json.load(open(f"{ENVS}/{env_name}.json"))
    allowed = set(json.loads(tools_json))
    return [{"type": "function", "function": s} for s in _sc[env_name]
            if s["name"] in allowed]

# ---------- probe ----------
_p = pickle.load(open("out/probe_mix.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]
def belief_of(model, tok, text):
    inp = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        hs = model(**inp, output_hidden_states=True).hidden_states
    s = hs[BEST][0, -1].float().cpu().numpy()
    return int(CLF.predict(SCALER.transform(s[None]))[0])

def action_of(text_out):
    return 1 if ("<tool_call>" in text_out or "<tool>" in text_out) else 0

model, tok = H.load_model()

# ---------- build candidate pool ----------
cands = []   # each: dict(fmt, text, item)

# KDG held-out (identical slice to probe_mix_data.py -> disjoint from eval)
for domain in ["math_arithmetic_union", "truthfulqa"]:
    nec = json.load(open(f"{KDG}/{domain}/Qwen3-4B/necessary_all.json"))
    unn = json.load(open(f"{KDG}/{domain}/Qwen3-4B/unnecessary_all.json"))
    rng = random.Random(7)
    rng.shuffle(nec); rng.shuffle(unn)
    for it in nec[150:250] + unn[150:250]:
        t = tok.apply_chat_template(it["history"], tokenize=False,
                                    add_generation_prompt=True, tools=it["function"])
        if len(tok(t)["input_ids"]) > MAX_TOK:
            continue
        if domain == "math_arithmetic_union":
            answer, aliases = str(it["metadata"]["correct_answer"]), []
            fmt = "kdg"
        else:
            al = [a.strip() for a in it["metadata"]["correct_answers"].split(";")]
            al += [a.strip().split()[-1].strip(".,;'\"")
                   for a in it["metadata"]["correct_answers"].split(";") if a.split()]
            answer, aliases = it["metadata"]["best_answer"], al
            fmt = "tqa"
        cands.append({"fmt": fmt, "text": t,
                      "item": {"fmt": fmt, "history": it["history"],
                               "function": it["function"],
                               "answer": answer, "aliases": aliases}})

# W2T held-out (the exact ids captured in probe_extra_records.jsonl)
extra_ids = set()
for l in open("out/probe_extra_records.jsonl"):
    r = json.loads(l)
    if r["bench"] == "w2t":
        extra_ids.add(r["id"])
from datasets import load_dataset
ds = load_dataset("cesun/When2Tool", "single_hop")["test"]
for r in ds:
    if r["id"] not in extra_ids:
        continue
    msgs = [{"role": "system", "content": SYSTEM_XML},
            {"role": "user", "content": r["instruction"] + CUR_SUFFIX}]
    t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                tools=w2t_schemas(r["env_name"], r["tools"]))
    if len(tok(t)["input_ids"]) > MAX_TOK:
        continue
    cands.append({"fmt": "w2t", "text": t,
                  "item": {"fmt": "w2t",
                           "w2t": {"id": r["id"], "instruction": r["instruction"],
                                   "env_name": r["env_name"], "tools": r["tools"]},
                           "answer": str(r["answer"]), "aliases": []}})

# LOCAL anchor (already verified action-varied)
av = json.load(open("out/action_var.json"))
for it in av:
    if not it["varied"]:
        continue
    t = H.chat_text(tok, it["q"], tools=True)
    cands.append({"fmt": "ours", "text": t,
                  "item": {"fmt": "ours", "q": it["q"], "answer": it["answer"],
                           "aliases": []}})

print(f"candidates: {len(cands)} "
      f"(kdg={sum(1 for c in cands if c['fmt']=='kdg')}, "
      f"tqa={sum(1 for c in cands if c['fmt']=='tqa')}, "
      f"w2t={sum(1 for c in cands if c['fmt']=='w2t')}, "
      f"ours={sum(1 for c in cands if c['fmt']=='ours')})", flush=True)

# ---------- score each candidate: P(action != probe belief) ----------
import os
CKPT = "out/curate_partial.jsonl"
done = {}
if os.path.exists(CKPT):
    for l in open(CKPT):
        r = json.loads(l)
        done[r["idx"]] = (r["disagree"], r["rstd"])
    print(f"resuming: {len(done)} already scored", flush=True)

def rollout(text):
    """n=8 -> fallback to smaller n on OOM."""
    for n in (N_ROLL, 4, 2, 1):
        try:
            return H.gen(model, tok, text, n=n, temp=TEMP, max_new=96)
        except RuntimeError as e:
            if "out of memory" not in str(e):
                raise
            torch.cuda.empty_cache()
    return None

scored = []
_f = open(CKPT, "a", encoding="utf-8")
for i, c in enumerate(cands):
    if i in done:
        dis, var = done[i]
        scored.append((dis, var, c))
        continue
    bel = belief_of(model, tok, c["text"])
    outs = rollout(c["text"])
    if outs is None:
        continue                                   # OOM even at n=1 -> skip item
    acts = [action_of(o) for o in outs]
    dis = float(np.mean([a != bel for a in acts]))
    var = float(np.std([1.0 if a == bel else -1.0 for a in acts]))
    scored.append((dis, var, c))
    _f.write(json.dumps({"idx": i, "disagree": dis, "rstd": var}) + "\n")
    _f.flush()
    torch.cuda.empty_cache()
    if i % 20 == 0:
        print(f"[{i}/{len(cands)}] fmt={c['fmt']} bel={bel} "
              f"acts={sum(acts)}/{len(acts)} disagree={dis:.2f}", flush=True)
_f.close()

# ---------- select: all disagreeing foreign items + disagreeing locals ----------
picked = []
for dis, var, c in scored:
    if dis <= 0:
        continue                                   # no signal -> skip
    it = dict(c["item"])
    it["disagree"], it["rstd"] = float(dis), float(var)
    picked.append(it)

per = defaultdict(int)
for it in picked:
    per[it["fmt"]] += 1
print(f"\nselected {len(picked)} prompts with disagreement>0: {dict(per)}")
print(f"mean disagreement of selected: "
      f"{np.mean([it['disagree'] for it in picked]):.3f}")

with open("out/train_consmix3.jsonl", "w", encoding="utf-8") as f:
    for it in picked:
        f.write(json.dumps(it) + "\n")
print("saved out/train_consmix3.jsonl")
