"""Late-layer steering: intervene where the decision is actually WRITTEN.

All prior steering was at layer 21 (belief layer). Timeline + patching show the
call decision is written at layers 34-36. Does steering closer to the write
point work better — or worse?

Per-layer probes retrained on pooled states; single-layer steering at
30 / 34 / 35, alpha=1.0 x mean-norm, suppress direction, 40 arith items.
"""
import json
import random
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"
LAYERS = [30, 34, 35]

S_loc = np.load("out/states.npz")["states"]
y_loc = np.array([json.loads(l)["necessity"] for l in open("out/actions.jsonl")])
S_ext = np.load("out/probe_extra_states.npz")["states"]
rec = [json.loads(l) for l in open("out/probe_extra_records.jsonl")]
y_ext = np.array([r["necessity"] for r in rec])
S = np.concatenate([S_loc, S_ext], axis=0)
y = np.concatenate([y_loc, y_ext])

probes = {}
for l in LAYERS + [21]:
    sc = StandardScaler().fit(S[:, l, :])
    clf = LogisticRegression(max_iter=1500).fit(sc.transform(S[:, l, :]), y)
    w = (clf.coef_[0] / sc.scale_).astype(np.float32)
    nw = np.linalg.norm(w)
    probes[l] = {"w_hat": (w / nw if nw > 0 else w),
                 "mn": float(np.linalg.norm(S[:, l, :], axis=1).mean())}
    print(f"layer {l}: probe ready, mean||h|| {probes[l]['mn']:.1f}", flush=True)

model, tok = H.load_model()
H.tok_global = tok

_state = {"alpha": 0.0, "layer": None}


def make_hook(layer_idx):
    def hook(module, inputs, out):
        if _state["alpha"] == 0 or _state["layer"] != layer_idx:
            return None
        p = probes[layer_idx]
        v = torch.tensor(-1.0 * _state["alpha"] * p["mn"] * p["w_hat"],
                         dtype=torch.bfloat16, device="cuda")[None, None, :]
        h = out[0] if isinstance(out, tuple) else out
        h = h + v
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return hook


for l in LAYERS + [21]:
    model.model.layers[l - 1].register_forward_hook(make_hook(l))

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
for l in [21, 30, 34, 35]:
    _state["layer"] = l
    _state["alpha"] = 1.0
    calls, raws = 0, []
    for t in items:
        o = H.gen(model, tok, t, n=1, temp=0, max_new=96)[0]
        calls += "<tool_call>" in o
        raws.append(o[:110])
    results[l] = {"call_rate": calls / len(items), "samples": raws[:3]}
    print(f"steer layer {l} alpha=1.0  call-rate {calls/len(items):.3f}", flush=True)

_state["alpha"] = 0.0
json.dump(results, open("out/steer_late.json", "w"), indent=2)
for l in results:
    print(f"\n--- layer {l} samples ---")
    for s in results[l]["samples"]:
        print("  ", repr(s))
print("\nsaved -> out/steer_late.json")
