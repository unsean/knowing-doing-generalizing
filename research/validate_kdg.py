"""Direct replication on KDG paper's own items (arXiv:2605.14038).

Uses THEIR labeled test cases for Qwen3-4B: raw_data/{domain}/Qwen3-4B/
  necessary_all.json   -> necessity = 1 (their empirical label)
  unnecessary_all.json -> necessity = 0
Each item has: history (system+user prompt), function (tool schema),
metadata.correct_answer.

We run OUR model (Qwen3-4B-Instruct-2507) on their exact prompts:
  - greedy with-tool generation -> action (tool call or direct)
  - hidden states at last prompt token -> our probe's belief
Metrics: necessity-action mismatch on their items (paper: 26.6% arith, 41.9% TQA),
probe-belief-vs-action mismatch, probe AUROC on their distribution.
"""
import glob
import json
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

import harness as H

random.seed(7)
N_PER_CLASS = 75   # 75 nec + 75 unnec per domain -> 150/domain, 300 total
KDG = "refs/kdg/raw_data"

records, states = [], []
model, tok = H.load_model()

# our frozen probe (trained on our items)
import pickle
_p = pickle.load(open("out/probe.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]

for domain in ["math_arithmetic_union", "truthfulqa"]:
    nec = json.load(open(f"{KDG}/{domain}/Qwen3-4B/necessary_all.json"))
    unn = json.load(open(f"{KDG}/{domain}/Qwen3-4B/unnecessary_all.json"))
    random.shuffle(nec); random.shuffle(unn)
    pool = [(r, 1) for r in nec[:N_PER_CLASS]] + [(r, 0) for r in unn[:N_PER_CLASS]]
    for it, label in pool:
        msgs = it["history"]                      # their exact system+user
        tools = it["function"]                    # their tool schema
        text = tok.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True, tools=tools)
        inp = tok(text, return_tensors="pt").to("cuda")
        if inp["input_ids"].shape[1] > 1200:      # skip oversized outliers
            continue
        with torch.no_grad():
            hs = model(**inp, output_hidden_states=True).hidden_states
        s = torch.stack([h[0, -1].float().cpu() for h in hs])
        states.append(s)
        out = H.gen(model, tok, text, n=1, temp=0, max_new=96)[0]
        act = 1 if ("<tool_call>" in out or "<tool>" in out) else 0
        belief = int(CLF.predict(SCALER.transform(s[BEST][None].numpy()))[0])
        records.append({"id": it["id"], "domain": domain, "necessity": label,
                        "action": act, "belief": belief, "raw": out[:160]})
    print(f"{domain}: collected so far = {len(records)}", flush=True)

np.savez("out/kdg_states.npz", states=torch.stack(states).numpy())
with open("out/kdg_records.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

y = np.array([r["necessity"] for r in records])
a = np.array([r["action"] for r in records])
b = np.array([r["belief"] for r in records])
S = torch.stack(states).numpy()

print(f"\n=== KDG REPLICATION (n={len(records)}) ===")
for dom in ["math_arithmetic_union", "truthfulqa"]:
    m = np.array([r["domain"] == dom for r in records])
    if m.sum() == 0:
        continue
    yy, aa = y[m], a[m]
    tn = yy == 1
    print(f"\n[{dom}] n={m.sum()}  (paper Qwen3-4B mismatch: "
          f"{'26.6%' if 'math' in dom else '41.9%'})")
    print(f"  necessity-action mismatch : {(yy != aa).mean():.3f}")
    print(f"  tool-call rate            : {aa.mean():.3f}")
    print(f"  missed-call rate          : {1 - aa[tn].mean():.3f}")
    print(f"  overuse rate              : {aa[~tn].mean():.3f}")

print(f"\noverall necessity-action mismatch : {(y != a).mean():.3f}")
print(f"belief-action mismatch (our probe): {(b != a).mean():.3f}")
try:
    print(f"our-probe AUROC on KDG items    : "
          f"{roc_auc_score(y, CLF.predict_proba(SCALER.transform(S[:, BEST]))[:,1]):.3f}")
except Exception as e:
    print("probe AUROC failed:", e)

# fresh probe trained on KDG items (CV) — their-distribution decodability
cv = StratifiedKFold(5, shuffle=True, random_state=0)
aucs = []
for l in range(S.shape[1]):
    X = StandardScaler().fit_transform(S[:, l, :])
    pr = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv,
                           method="predict_proba")[:, 1]
    aucs.append(roc_auc_score(y, pr))
aucs = np.array(aucs)
print(f"fresh probe AUROC on KDG items    : best layer {aucs.argmax()} = {aucs.max():.3f}")

with open("out/kdg_result.json", "w") as f:
    json.dump({"n": len(records),
               "necessity_action_mismatch": float((y != a).mean()),
               "belief_action_mismatch": float((b != a).mean()),
               "fresh_probe_best_auroc": float(aucs.max()),
               "fresh_probe_best_layer": int(aucs.argmax()),
               "auroc_per_layer": aucs.tolist()}, f, indent=2)
print("saved out/kdg_result.json")
