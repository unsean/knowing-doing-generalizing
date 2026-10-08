"""Train per-layer logistic probes on hidden states -> predict necessity.
Then measure the knowing-doing gap: mismatch between probed necessity and action."""
import json
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler

states = np.load("out/states.npz")["states"]          # [N, L+1, H]
rows = [json.loads(l) for l in open("out/actions.jsonl", encoding="utf-8")]
N, LP1, H = states.shape
y = np.array([r["necessity"] for r in rows])
act = np.array([1 if r["action"] == "tool" else 0 for r in rows])

print(f"N={N}, layers={LP1}, necessity rate={y.mean():.2f}, tool-call rate={act.mean():.2f}")

cv = StratifiedKFold(5, shuffle=True, random_state=0)
aucs, preds_per_layer = [], []
from sklearn.metrics import roc_auc_score
for l in range(LP1):
    X = StandardScaler().fit_transform(states[:, l, :])
    clf = LogisticRegression(max_iter=2000, C=1.0)
    prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    aucs.append(roc_auc_score(y, prob))
    preds_per_layer.append(prob)

aucs = np.array(aucs)
best = int(aucs.argmax())
print(f"best layer = {best} AUROC = {aucs[best]:.3f}")
for l in range(0, LP1, 4):
    print(f"  layer {l:2d}: AUROC {aucs[l]:.3f}")

# --- knowing-doing gap at best layer ---
probe_pred = (preds_per_layer[best] > 0.5).astype(int)
mismatch_belief_action = (probe_pred != act).mean()          # cognition vs action
mismatch_need_action = (y != act).mean()                     # true necessity vs action

print("\n=== KNOWING-DOING GAP (base model, tools available) ===")
print(f"probe-belief vs action mismatch : {mismatch_belief_action:.3f} ({int((probe_pred!=act).sum())}/{N})")
print(f"true-necessity vs action error  : {mismatch_need_action:.3f} ({int((y!=act).sum())}/{N})")

# breakdown
tn = y == 1
print("\nbreakdown by necessity:")
print(f"  needed tool  (n={tn.sum()}): called={act[tn].mean():.2f}  <- missed-call rate {1-act[tn].mean():.2f}")
print(f"  not needed   (n={(~tn).sum()}): called={act[~tn].mean():.2f}  <- overuse rate {act[~tn].mean():.2f}")
print(f"  probe says needed on needed-items   : {probe_pred[tn].mean():.2f}")
print(f"  probe says needed on unneeded-items : {probe_pred[~tn].mean():.2f}")

with open("out/phase1_result.json", "w") as f:
    json.dump({"auroc_per_layer": aucs.tolist(), "best_layer": best,
               "best_auroc": float(aucs[best]),
               "belief_action_mismatch": float(mismatch_belief_action),
               "necessity_action_error": float(mismatch_need_action),
               "tool_call_rate": float(act.mean()),
               "missed_call_rate": float(1 - act[tn].mean()),
               "overuse_rate": float(act[~tn].mean())}, f, indent=2)
print("\nsaved out/phase1_result.json")

# persist the best probe (scaler + clf + layer) for RL reward and eval
scaler = StandardScaler().fit(states[:, best, :])
clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(states[:, best, :]), y)
with open("out/probe.pkl", "wb") as f:
    pickle.dump({"scaler": scaler, "clf": clf, "layer": best}, f)
print(f"saved probe -> out/probe.pkl (layer {best})")
