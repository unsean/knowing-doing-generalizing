"""Direction-balanced re-selection of the disagreement-curated training set.

Why: consmix3 fixed the signal-density bottleneck (322/720 flips) but the
correction overshot one direction — overuse collapsed (55%->10%) while
missed-calls exploded (39%->82%). Diagnosis: the selected prompts were
dominated by bel=0 disagreements ("don't call" pressure), so GRPO learned a
global call-less prior instead of per-context discrimination.

This script:
  1. rebuilds the EXACT candidate pool from curate_disagree.py (same seeds),
  2. computes probe belief bel for every selected item (1 fwd pass each),
  3. balances both directions: bel=0 items teach don't-call, bel=1 teach call,
  4. writes out/train_consmix4.jsonl.

bel=0 + disagree>0 -> sampled actions over-call vs belief (don't-call signal)
bel=1 + disagree>0 -> sampled actions under-call vs belief (call signal)
"""
import json
import pickle
import random

import numpy as np
import torch

import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"
ENVS = "refs/when2tool/envs"
MAX_TOK = 1100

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

_p = pickle.load(open("out/probe_mix.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]
def belief_of(model, tok, text):
    inp = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        hs = model(**inp, output_hidden_states=True).hidden_states
    s = hs[BEST][0, -1].float().cpu().numpy()
    return int(CLF.predict(SCALER.transform(s[None]))[0])

model, tok = H.load_model()

# ---------- rebuild the exact same candidate pool ----------
cands = []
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

av = json.load(open("out/action_var.json"))
for it in av:
    if not it["varied"]:
        continue
    t = H.chat_text(tok, it["q"], tools=True)
    cands.append({"fmt": "ours", "text": t,
                  "item": {"fmt": "ours", "q": it["q"], "answer": it["answer"],
                           "aliases": []}})

print(f"candidates rebuilt: {len(cands)}", flush=True)

# ---------- join with existing disagreement scores ----------
done = {}
for l in open("out/curate_partial.jsonl"):
    r = json.loads(l)
    done[r["idx"]] = (r["disagree"], r["rstd"])
print(f"scored candidates: {len(done)}", flush=True)

# ---------- compute bel for every disagreeing candidate ----------
bel_map = {}
for i, c in enumerate(cands):
    if i not in done or done[i][0] <= 0:
        continue
    bel_map[i] = belief_of(model, tok, c["text"])
    if len(bel_map) % 20 == 0:
        print(f"belief: {len(bel_map)}", flush=True)
    torch.cuda.empty_cache()

# ---------- balanced selection ----------
dir0, dir1 = [], []
for i, bel in bel_map.items():
    dis, var = done[i]
    it = dict(cands[i]["item"])
    it["disagree"], it["rstd"], it["bel"] = float(dis), float(var), int(bel)
    (dir1 if bel == 1 else dir0).append(it)

# rank within each direction: prefer learnable prompts (rstd>0) then high dis
key = lambda it: (it["rstd"] > 0, it["disagree"])
dir0.sort(key=key, reverse=True)
dir1.sort(key=key, reverse=True)
n = min(len(dir0), len(dir1))
picked = dir0[:n] + dir1[:n]
random.Random(11).shuffle(picked)

from collections import Counter
print(f"\nbel=0 (don't-call) pool: {len(dir0)} | bel=1 (call) pool: {len(dir1)}")
print(f"balanced selection: {len(picked)} ({n} each direction)")
print("by fmt:", dict(Counter(it["fmt"] for it in picked)))
print("with rstd>0 (learnable):",
      sum(1 for it in picked if it["rstd"] > 0), "/", len(picked))

with open("out/train_consmix4.jsonl", "w", encoding="utf-8") as f:
    for it in picked:
        f.write(json.dumps(it) + "\n")
print("saved out/train_consmix4.jsonl")
