"""Multi-distribution probe: train on local + KDG-holdout + W2T-holdout states.

Rationale: the local probe transfers poorly (belief-label agreement 0.51-0.64 on
benchmarks) -> consistency reward was bounded by probe calibration. A probe
trained on all three prompt distributions should read necessity everywhere.

We report per-domain CV AUROC + pooled CV AUROC, pick the layer maximizing the
pooled score, then fit on all data and freeze -> out/probe_mix.pkl
"""
import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

# ---- local ----
S_loc = np.load("out/states.npz")["states"]                       # [140,L,H]
y_loc = np.array([json.loads(l)["necessity"] for l in open("out/actions.jsonl")])
d_loc = np.array(["local"] * len(y_loc))

# ---- KDG + W2T held-out (never in eval) ----
S_ext = np.load("out/probe_extra_states.npz")["states"]
rec = [json.loads(l) for l in open("out/probe_extra_records.jsonl")]
y_ext = np.array([r["necessity"] for r in rec])
d_ext = np.array([r["bench"] + "/" + r["domain"] for r in rec])

S = np.concatenate([S_loc, S_ext], axis=0)
y = np.concatenate([y_loc, y_ext])
d = np.concatenate([d_loc, d_ext])
print(f"N={len(y)}  domains={sorted(set(d))}")
for dom in sorted(set(d)):
    m = d == dom
    print(f"  {dom:45s} n={m.sum():4d}  nec-rate {y[m].mean():.2f}")

# ---- per-layer CV AUROC (pooled + per-domain) ----
cv = StratifiedKFold(5, shuffle=True, random_state=0)
L = S.shape[1]
best_l, best_pool, per_dom_aucs = None, -1, {}
report_layers = []
for l in range(L):
    X = StandardScaler().fit_transform(S[:, l, :])
    pr = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv,
                           method="predict_proba")[:, 1]
    pool_auc = roc_auc_score(y, pr)
    report_layers.append(pool_auc)
    if pool_auc > best_pool:
        best_pool, best_l = pool_auc, l
        per_dom_aucs = {dom: roc_auc_score(y[d == dom], pr[d == dom])
                        for dom in set(d) if len(set(y[d == dom])) == 2}

print(f"\nbest pooled layer = {best_l}  AUROC={best_pool:.3f}")
for dom, a in sorted(per_dom_aucs.items()):
    print(f"  {dom:45s} AUROC={a:.3f}")
for l in range(0, L, 6):
    print(f"  layer {l:2d}: pooled {report_layers[l]:.3f}")

# ---- fit best layer on ALL data, freeze ----
scaler = StandardScaler().fit(S[:, best_l, :])
clf = LogisticRegression(max_iter=2000).fit(scaler.transform(S[:, best_l, :]), y)
with open("out/probe_mix.pkl", "wb") as f:
    pickle.dump({"scaler": scaler, "clf": clf, "layer": int(best_l)}, f)
json.dump({"best_layer": int(best_l), "pooled_auroc": float(best_pool),
           "per_domain": {k: float(v) for k, v in per_dom_aucs.items()}},
          open("out/probe_mix_result.json", "w"), indent=2)
print(f"saved out/probe_mix.pkl (layer {best_l})")
