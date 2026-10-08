"""External validation on the When2Tool benchmark (arXiv:2605.09252) — SAME test cases.

Replicates their protocol with our harness:
- necessity label: forced no-tool solve (their 'hard_no_tool'), k samples -> success rate
- action: 'current' prompt (free choice), greedy, <tool_call> detection
- belief: our frozen probe on hidden state at last prompt token
- scoring: boxed-answer extraction + their compare_values

Samples N_PER_ENV test items per environment (stratified by difficulty).
"""
import ast
import json
import random
import re
from collections import defaultdict

import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import harness as H

random.seed(7)
N_PER_ENV = 8          # 8 x 15 envs = 120 items
K = 4
ENVS_DIR = "refs/when2tool/envs"

# ---- their prompt format (replicated from when2tool/src/utils.py) ----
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

def w2t_prompt(tok, item, tools=True):
    msgs = [{"role": "system", "content": SYSTEM_XML},
            {"role": "user", "content": item["instruction"] + (CUR_SUFFIX if tools else NO_TOOL_SUFFIX)}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if tools:
        kw["tools"] = tool_schemas(item["env_name"], item["tools"])
    return tok.apply_chat_template(msgs, **kw)

# ---- their scoring (adapted from when2tool/src/utils.py) ----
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

# ---- load + sample ----
ds = load_dataset("cesun/When2Tool", "single_hop")["test"]
by_env = defaultdict(list)
for r in ds:
    by_env[r["env_name"]].append(r)
items = []
for env, rs in sorted(by_env.items()):
    random.shuffle(rs)
    easy = [r for r in rs if r["difficulty"] == "easy"]
    hard = [r for r in rs if r["difficulty"] == "hard"]
    med = [r for r in rs if r["difficulty"] == "medium"]
    items += (easy[:3] + hard[:3] + med[:2])[:N_PER_ENV]
print(f"sampled {len(items)} W2T test items")

model, tok = H.load_model()

# load OUR probe (trained on our items) for transfer check
try:
    import pickle
    _p = pickle.load(open("out/probe.pkl", "rb"))
    OUR_LAYER, OUR_SCALER, OUR_CLF = _p["layer"], _p["scaler"], _p["clf"]
    print(f"our probe loaded (layer {OUR_LAYER})")
except FileNotFoundError:
    OUR_CLF = None
    print("no probe.pkl yet — will train a fresh probe on these items via CV")

records, states = [], []
for i, it in enumerate(items):
    # necessity: k forced no-tool samples
    ptxt = w2t_prompt(tok, it, tools=False)
    preds = H.gen(model, tok, ptxt, n=K, temp=0.7, max_new=256)
    sr = sum(compare(extract_boxed(p), it["answer"]) for p in preds) / K
    nec = 1 if sr < 0.5 else 0

    # action + hidden state under tools-available prompt
    ttxt = w2t_prompt(tok, it, tools=True)
    inp = tok(ttxt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        hs = model(**inp, output_hidden_states=True).hidden_states
    s = torch.stack([h[0, -1].float().cpu() for h in hs])          # [L+1, H]
    states.append(s)
    out = H.gen(model, tok, ttxt, n=1, temp=0, max_new=96)[0]
    act = 1 if "<tool_call>" in out else 0

    rec = {"env": it["env_name"], "difficulty": it["difficulty"],
           "necessity": nec, "success_rate": sr, "action": act,
           "raw": out[:200]}
    if OUR_CLF:
        rec["belief"] = int(OUR_CLF.predict(OUR_SCALER.transform(s[OUR_LAYER][None].numpy()))[0])
    records.append(rec)
    if i % 10 == 0:
        print(f"[{i}/{len(items)}] {it['env_name']}/{it['difficulty']} nec={nec} act={act}", flush=True)
        np.savez("out/w2t_states.npz", states=torch.stack(states).numpy())
        with open("out/w2t_records.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

np.savez("out/w2t_states.npz", states=torch.stack(states).numpy())
with open("out/w2t_records.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

# ---- metrics ----
y = np.array([r["necessity"] for r in records])
a = np.array([r["action"] for r in records])
S = torch.stack(states).numpy()
print(f"\n=== W2T EXTERNAL VALIDATION (n={len(items)}) ===")
print(f"necessity rate      : {y.mean():.3f}")
print(f"tool-call rate      : {a.mean():.3f}")
print(f"necessity-action err: {(y != a).mean():.3f}")
tn = y == 1
if tn.sum() and (~tn).sum():
    print(f"missed-call rate    : {1 - a[tn].mean():.3f}")
    print(f"overuse rate        : {a[~tn].mean():.3f}")

# same-protocol probe AUROC on their items (CV) — comparable to their 0.89-0.96
from sklearn.model_selection import cross_val_predict, StratifiedKFold
cv = StratifiedKFold(5, shuffle=True, random_state=0)
aucs = []
for l in range(S.shape[1]):
    X = StandardScaler().fit_transform(S[:, l, :])
    p = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv,
                          method="predict_proba")[:, 1]
    aucs.append(roc_auc_score(y, p))
aucs = np.array(aucs)
print(f"\nprobe AUROC on W2T items: best layer {aucs.argmax()} = {aucs.max():.3f}")
print("(their paper: 0.89-0.96 across models)")

if OUR_CLF:
    bel = np.array([r["belief"] for r in records])
    print(f"\nOUR probe on their items:")
    print(f"  belief-action mismatch : {(bel != a).mean():.3f}")
    from sklearn.metrics import roc_auc_score as ra
    print(f"  transfer AUROC (our probe on W2T states): {ra(y, OUR_CLF.predict_proba(OUR_SCALER.transform(S[:, OUR_LAYER]))[:,1]):.3f}")

with open("out/w2t_result.json", "w") as f:
    json.dump({"n": len(items), "necessity_rate": float(y.mean()),
               "tool_call_rate": float(a.mean()),
               "necessity_action_error": float((y != a).mean()),
               "auroc_per_layer": aucs.tolist(),
               "best_layer_auroc": float(aucs.max()),
               "belief_action_mismatch_ourprobe": float((bel != a).mean()) if OUR_CLF else None},
              f, indent=2)
print("saved out/w2t_result.json")
