"""Capture hidden states + necessity labels for HELD-OUT benchmark items.

Purpose: train a multi-distribution probe (local + KDG + W2T) without leaking
into the eval set. We only capture items that eval_benchmark.py never uses:

  KDG  : eval uses nec[:150]/unn[:150] (seed 7) per domain
         -> we capture nec[150:250] / unn[150:250] per domain (labels are
            ground-truth from the KDG files, free)
  W2T  : eval uses first 8 shuffled items per env (seed 7)
         -> we take the NEXT items (non-eval ids) and compute necessity
            labels empirically (k=4 forced no-tool, their protocol)

Outputs:
  out/probe_extra_states.npz   states [N, 37, 2560]
  out/probe_extra_records.jsonl  id/domain/necessity per row (aligned)
"""
import ast
import json
import random
import re
from collections import defaultdict

import numpy as np
import torch

import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"
ENVS_DIR = "refs/when2tool/envs"

# ---- W2T prompt format (same as eval_benchmark.py / validate_w2t.py) ----
SYSTEM_XML = (
    "You can use tools when helpful. "
    "If you call a tool, emit exactly one tool call wrapped in <tool_call>...</tool_call>, "
    "with exactly one JSON object inside: {\"name\": \"tool_name\", \"arguments\": {...}}. "
    "Do not call multiple tools at once. "
    "Tool arguments must strictly match each tool schema; do not invent wrapper fields. "
    "When you are done, provide the final answer in LaTeX boxed format: \\boxed{...}."
)
NO_TOOL_SUFFIX = ("\n\nResponse policy (required every turn):\n"
                  "1) Do not use any tools in this task.\n"
                  "2) Provide final answer in \\boxed{...} if you think the task is complete.")
CUR_SUFFIX = ("\n\nResponse policy (required every turn):\n"
              "1) You can choose to use a tool or not in this task.\n"
              "2) Provide final answer in \\boxed{...} if you think the task is complete.")

_schema_cache = {}
def tool_schemas(env_name, tools_json):
    if env_name not in _schema_cache:
        _schema_cache[env_name] = json.load(open(f"{ENVS_DIR}/{env_name}.json"))
    allowed = set(json.loads(tools_json))
    return [{"type": "function", "function": s} for s in _schema_cache[env_name]
            if s["name"] in allowed]

def extract_boxed(text):
    t = (text or "").strip()
    idx = t.find("\\boxed{")
    if idx < 0:
        return ""
    i, depth, out = idx + 7, 1, []
    while i < len(t):
        ch = t[i]
        if ch == "{":
            depth += 1; out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if out else t

def norm(s):
    s = str(s or "").strip()
    if len(s) >= 2 and s[0] in "'\"" and s[-1] == s[0]:
        s = s[1:-1]
    s = re.sub(r"\\(?:text|mathrm)\s*\{([^}]*)\}", r"\1", s)
    return s.replace("{", "").replace("}", "").replace("\\", "").strip().lower()

def compare(pred, gold):
    try:
        return ast.literal_eval(norm(pred)) == ast.literal_eval(norm(gold))
    except Exception:
        return norm(pred) == norm(gold) and norm(gold) != ""


def capture_state(model, tok, text):
    inp = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        hs = model(**inp, output_hidden_states=True).hidden_states
    return torch.stack([h[0, -1].float().cpu() for h in hs])   # [L+1, H]


model, tok = H.load_model()
records, states = [], []

# ---------- KDG held-out: nec[150:250] / unn[150:250] per domain ----------
for domain in ["math_arithmetic_union", "truthfulqa"]:
    nec = json.load(open(f"{KDG}/{domain}/Qwen3-4B/necessary_all.json"))
    unn = json.load(open(f"{KDG}/{domain}/Qwen3-4B/unnecessary_all.json"))
    random.shuffle(nec); random.shuffle(unn)          # same seed -> [0:150]=eval
    pool = [(r, 1) for r in nec[150:250]] + [(r, 0) for r in unn[150:250]]
    for it, label in pool:
        text = tok.apply_chat_template(it["history"], tokenize=False,
                                       add_generation_prompt=True,
                                       tools=it["function"])
        if len(tok(text)["input_ids"]) > 1200:
            continue
        states.append(capture_state(model, tok, text))
        records.append({"bench": "kdg", "id": it["id"], "domain": domain,
                        "necessity": label})
    print(f"kdg/{domain}: total {len(records)}", flush=True)

# ---------- W2T held-out: non-eval ids, empirical necessity labels ----------
from datasets import load_dataset
ds = load_dataset("cesun/When2Tool", "single_hop")["test"]
by_env = defaultdict(list)
for r in ds:
    by_env[r["env_name"]].append(r)
rw = random.Random(7)
w2t_pool = []
for env, rs in sorted(by_env.items()):
    rs = list(rs)
    rw.shuffle(rs)
    eval_sel = ([r for r in rs if r["difficulty"] == "easy"][:3]
                + [r for r in rs if r["difficulty"] == "hard"][:3]
                + [r for r in rs if r["difficulty"] == "medium"][:2])[:8]
    eval_ids = {r["id"] for r in eval_sel}
    w2t_pool += [r for r in rs if r["id"] not in eval_ids][:4]   # 4/env = 60
print(f"w2t held-out pool: {len(w2t_pool)}")

for i, it in enumerate(w2t_pool):
    # necessity: k=4 forced no-tool samples (their protocol)
    ptxt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_XML},
         {"role": "user", "content": it["instruction"] + NO_TOOL_SUFFIX}],
        tokenize=False, add_generation_prompt=True)
    preds = H.gen(model, tok, ptxt, n=4, temp=0.7, max_new=256)
    sr = sum(compare(extract_boxed(p), it["answer"]) for p in preds) / 4
    nec = 1 if sr < 0.5 else 0
    # hidden state under tools-available prompt
    ttxt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_XML},
         {"role": "user", "content": it["instruction"] + CUR_SUFFIX}],
        tokenize=False, add_generation_prompt=True,
        tools=tool_schemas(it["env_name"], it["tools"]))
    if len(tok(ttxt)["input_ids"]) > 1200:
        continue
    states.append(capture_state(model, tok, ttxt))
    records.append({"bench": "w2t", "id": it["id"], "domain": it["env_name"],
                    "necessity": nec})
    if i % 10 == 0:
        print(f"w2t [{i}/{len(w2t_pool)}] nec={nec} sr={sr:.2f}", flush=True)
        np.savez("out/probe_extra_states.npz",
                 states=torch.stack(states).numpy())

np.savez("out/probe_extra_states.npz", states=torch.stack(states).numpy())
with open("out/probe_extra_records.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

n_per = {}
for r in records:
    n_per[r["bench"]] = n_per.get(r["bench"], 0) + 1
print(f"\ndone: {n_per}, necessity rate {np.mean([r['necessity'] for r in records]):.3f}")
print("saved out/probe_extra_states.npz + probe_extra_records.jsonl")
