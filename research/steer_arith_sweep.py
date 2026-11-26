"""Arith steering sweep: can stronger/position-limited steering break the
saturated arithmetic call-prior?

Phase A showed alpha<=0.6*mean_norm does nothing, alpha=1.0 drops arith
calls 100%->60% but conditional steering still left arith at 90% calls
(46.3% mismatch vs oracle 17.3%). Two levers remain:
  1. larger alpha (1.5, 2.0, 3.0)
  2. steer only at the last prompt token (decision point) instead of all
     positions -- less disruption, possibly cleaner flip
Runs the 40-item arith-necessary subset (same as causal phase), prints
call rate per alpha/mode + sample raws for coherence check.
"""
import json, pickle, random
import numpy as np
import torch
import harness as H

random.seed(7)
_p = pickle.load(open("out/probe_mix.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]
w_raw = (CLF.coef_[0] / SCALER.scale_).astype(np.float32)
w_hat = w_raw / np.linalg.norm(w_raw)
extra = np.load("out/probe_extra_states.npz")["states"]
MN = float(np.linalg.norm(extra[:, BEST, :], axis=1).mean())
print(f"mean||h||={MN:.1f}", flush=True)

model, tok = H.load_model()
_vec = [None]     # (vec, last_only)
def hook(module, inputs, out):
    if _vec[0] is None:
        return None
    v, last_only = _vec[0]
    h = out[0] if isinstance(out, tuple) else out
    if last_only:
        h = h.clone()
        h[:, -1:, :] = h[:, -1:, :] + v
    else:
        h = h + v
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

model.model.layers[BEST - 1].register_forward_hook(hook)

def set_steer(sign, alpha, last_only=False):
    if alpha == 0:
        _vec[0] = None
    else:
        _vec[0] = (torch.tensor(sign * alpha * MN * w_hat,
                                dtype=torch.bfloat16, device='cuda')[None, None, :],
                   last_only)

# same 40 arith-necessary items as causal phase
KDG = "refs/kdg/raw_data"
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

for last_only in [False, True]:
    for alpha in [0.0, 1.0, 1.5, 2.0, 3.0]:
        raws = []
        calls = 0
        for t in items:
            set_steer(-1, alpha, last_only)
            out = H.gen(model, tok, t, n=1, temp=0, max_new=96)[0]
            calls += "<tool_call>" in out
            raws.append(out[:80])
        set_steer(0, 0)
        mode = "last-tok" if last_only else "all-pos "
        print(f"{mode} alpha={alpha:3.1f}  call-rate {calls/len(items):.3f}",
              flush=True)
        if alpha in (1.5, 3.0) and not last_only:
            for r in raws[:2]:
                print(f"    raw: {r!r}", flush=True)
