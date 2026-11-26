"""Arith fine sweep: locate the coherent suppression ceiling.

steer_arith_sweep.py found:
  all-pos  a=1.0 -> 0.600 (coherent) | a=1.5 -> 0.000 (degenerate)
  last-tok a<=2.0 -> 1.000           | a=3.0 -> 0.000 (unverified)

Question: is there an alpha in (1.0, 1.5) that fully suppresses arith calls
while keeping generation coherent? Also verify whether last-tok a=3.0 is
coherent or gibberish.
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

model, tok = H.load_model()
_vec = [None]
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

for mode_name, last_only, alphas in [
    ("all-pos", False, [1.1, 1.2, 1.3]),
    ("last-tok", True, [3.0]),
]:
    for alpha in alphas:
        calls = 0
        raws = []
        for t in items:
            set_steer(-1, alpha, last_only)
            out = H.gen(model, tok, t, n=1, temp=0, max_new=96)[0]
            calls += "<tool_call>" in out
            raws.append(out[:100])
        set_steer(0, 0)
        print(f"{mode_name} alpha={alpha:3.1f}  call-rate {calls/len(items):.3f}",
              flush=True)
        for r in raws[:3]:
            print(f"    raw: {r!r}", flush=True)
