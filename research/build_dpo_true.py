"""Relabel DPO pairs with GROUND-TRUTH necessity instead of probe belief (E1).

Why: consmix5 pairs were labeled by probe_mix beliefs — but those beliefs only
agree with true necessity ~76-87% on benchmark items. ~20% of the supervision
teaches the wrong direction. This script separates "noisy labels" from
"policy can't learn the boundary": identical prompts and completions, only
the chosen/rejected assignment changes to follow the true label.

Truth sources (all recoverable without the model):
  KDG   : which file the item came from (necessary_all->1, unnecessary_all->0)
  W2T   : out/probe_extra_records.jsonl necessity field (empirically computed)
  local : out/labels.jsonl necessity field joined via action_var.json q

Only the tokenizer is needed (prompt rebuilding + length filter).
Output: out/dpo_pairs_true.jsonl  (same schema + 'nec' true label + 'flipped')
"""
import json
import random
from collections import Counter, defaultdict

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

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(H.MODEL)

def norm(t):
    # dpo_pairs.jsonl lost some non-ASCII chars to encoding (— -> �);
    # strip non-ASCII on both sides so prompts match by content
    return "".join(c for c in t if ord(c) < 128)

# ---------- rebuild candidate pool (identical to balance_curate.py) + truth ----------
truth = {}   # templated prompt text -> true necessity

for domain in ["math_arithmetic_union", "truthfulqa"]:
    nec = json.load(open(f"{KDG}/{domain}/Qwen3-4B/necessary_all.json"))
    unn = json.load(open(f"{KDG}/{domain}/Qwen3-4B/unnecessary_all.json"))
    rng = random.Random(7)
    rng.shuffle(nec); rng.shuffle(unn)
    for it, label in [(r, 1) for r in nec[150:250]] + \
                     [(r, 0) for r in unn[150:250]]:
        t = tok.apply_chat_template(it["history"], tokenize=False,
                                    add_generation_prompt=True,
                                    tools=it["function"])
        if len(tok(t)["input_ids"]) > MAX_TOK:
            continue
        truth[norm(t)] = label

nec_by_id = {}
for l in open("out/probe_extra_records.jsonl"):
    r = json.loads(l)
    if r["bench"] == "w2t":
        nec_by_id[r["id"]] = r["necessity"]
from datasets import load_dataset
ds = load_dataset("cesun/When2Tool", "single_hop")["test"]
for r in ds:
    if r["id"] not in nec_by_id:
        continue
    msgs = [{"role": "system", "content": SYSTEM_XML},
            {"role": "user", "content": r["instruction"] + CUR_SUFFIX}]
    t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                tools=w2t_schemas(r["env_name"], r["tools"]))
    if len(tok(t)["input_ids"]) > MAX_TOK:
        continue
    truth[norm(t)] = nec_by_id[r["id"]]

lab = {r["q"]: r["necessity"] for r in
       (json.loads(l) for l in open("out/labels.jsonl", encoding="utf-8"))}
import os
if os.path.exists("out/labels_varied.jsonl"):
    lab.update({r["q"]: r["necessity"] for r in
                (json.loads(l)
                 for l in open("out/labels_varied.jsonl", encoding="utf-8"))})
for it in json.load(open("out/action_var.json")):
    if not it["varied"]:
        continue
    if it["q"] not in lab:
        continue
    t = H.chat_text(tok, it["q"], tools=True)
    truth[norm(t)] = lab[it["q"]]

print(f"prompt->truth map: {len(truth)}")

# ---------- relabel pairs by truth ----------
rows = [json.loads(l) for l in open("out/dpo_pairs_clean.jsonl",
                                   encoding="utf-8")]
out, missing, flipped = [], 0, 0
for r in rows:
    if norm(r["prompt"]) not in truth:
        missing += 1
        continue
    nec = truth[norm(r["prompt"])]
    nr = dict(r)
    nr["nec"] = nec
    nr["flipped"] = int(nec != r["bel"])
    if nec != r["bel"]:
        nr["chosen"], nr["rejected"] = r["rejected"], r["chosen"]
        flipped += 1
    nr["bel"] = nec   # keep schema identical for dpo_train.py
    out.append(nr)

print(f"pairs relabeled: {len(out)} | unmatched prompts: {missing}")
print(f"direction flipped (probe was wrong): {flipped}/{len(out)}")
print("true-label balance:", dict(Counter(r['nec'] for r in out)))
print("by fmt:", dict(Counter(r['fmt'] for r in out)))

with open("out/dpo_pairs_true.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print("saved out/dpo_pairs_true.jsonl")
