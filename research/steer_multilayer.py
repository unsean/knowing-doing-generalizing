"""Phase 3 — multi-layer steering vs the saturated arith prior.

Single-layer-21 steering hits a coherent ceiling (~45% residual calls).
Paper's future-work hypothesis: the prior is distributed, so spread smaller
pushes across several layers — each layer steered with its OWN probe direction
(probes retrained per layer on the pooled multi-distribution states).

Configs on the 40 arith-necessary items (suppress direction):
  multi [21,25,30] x alpha 0.33/0.6/1.0 each
Reference (known from earlier sweeps): single-layer-21 a=1.0 -> 60% calls,
a=1.1 -> 45% coherent ceiling, a>=1.3 degenerate.
"""
import json
import pickle
import random
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"
LAYERS = [21, 25, 30]

# ---------- train per-layer probes on pooled states (same data as probe_mix) ----------
S_loc = np.load("out/states.npz")["states"]
y_loc = np.array([json.loads(l)["necessity"] for l in open("out/actions.jsonl")])
S_ext = np.load("out/probe_extra_states.npz")["states"]
rec = [json.loads(l) for l in open("out/probe_extra_records.jsonl")]
y_ext = np.array([r["necessity"] for r in rec])
S = np.concatenate([S_loc, S_ext], axis=0)
y = np.concatenate([y_loc, y_ext])

probes = {}
for l in LAYERS:
    sc = StandardScaler().fit(S[:, l, :])
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(S[:, l, :]), y)
    w_raw = (clf.coef_[0] / sc.scale_).astype(np.float32)
    w_hat = w_raw / np.linalg.norm(w_raw)
    acc = clf.score(sc.transform(S[:, l, :]), y)
    probes[l] = {"w_hat": w_hat, "mn": float(np.linalg.norm(S[:, l, :], axis=1).mean())}
    print(f"layer {l}: train acc {acc:.3f}, mean||h|| {probes[l]['mn']:.1f}")

# ---------- model + multi-layer hooks ----------
model, tok = H.load_model()
H.tok_global = tok

_state = {"alpha": 0.0, "sign": -1}


def make_hook(layer_idx):
    def hook(module, inputs, out):
        if _state["alpha"] == 0:
            return None
        p = probes[layer_idx]
        v = torch.tensor(_state["sign"] * _state["alpha"] * p["mn"] * p["w_hat"],
                         dtype=torch.bfloat16, device="cuda")[None, None, :]
        h = out[0] if isinstance(out, tuple) else out
        h = h + v
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return hook


for l in LAYERS:
    model.model.layers[l - 1].register_forward_hook(make_hook(l))

# ---------- items ----------
nec = json.load(open(f"{KDG}/math_arithmetic_union/Qwen3-4B/necessary_all.json"))
random.shuffle(nec)
items = []
for it in nec[:150]:
    text = tok.apply_chat_template(it["history"], tokenize=False,
                                   add_generation_prompt=True, tools=it["function"])
    if len(tok(text)["input_ids"]) <= 1200:
        items.append(text)
items = items[:40]
print(f"{len(items)} arith items", flush=True)

results = {}
for alpha in [0.0, 0.33, 0.6, 1.0]:
    _state["alpha"] = alpha
    calls, raws = 0, []
    for t in items:
        o = H.gen(model, tok, t, n=1, temp=0, max_new=96)[0]
        calls += "<tool_call>" in o
        raws.append(o[:110])
    results[alpha] = {"call_rate": calls / len(items), "samples": raws[:4]}
    print(f"multi-layer alpha={alpha:4.2f}/layer  total~{alpha*len(LAYERS):.2f}  "
          f"call-rate {calls/len(items):.3f}", flush=True)

_state["alpha"] = 0.0
json.dump(results, open("out/steer_multilayer.json", "w"), indent=2)
print("\nsamples at alpha=1.0/layer:")
for s in results[1.0]["samples"]:
    print("  ", repr(s))
print("\nsaved -> out/steer_multilayer.json")
