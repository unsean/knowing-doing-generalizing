"""Fase 1: is the probe direction the right steering direction?

The probe direction encodes BELIEF (necessity). But belief and action are
nearly orthogonal in mid-layers — so most of the steering push may miss the
direction the output machinery reads. Test alternative: the mean-difference
direction between items the base policy actually calls vs answers directly
(the ACTION direction at layer 21), and a hybrid of the two.

Testbed: arith unnecessary items (base over-calls — the actual failure) +
arith necessary items (collateral-damage check).
Metrics: flip rate to correct action, coherence of output.
"""
import json, pickle, random
import numpy as np
import torch
import harness as H

random.seed(7)
_p = pickle.load(open("out/probe_mix.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]
w_probe = (CLF.coef_[0] / SCALER.scale_).astype(np.float32)
w_probe = w_probe / np.linalg.norm(w_probe)
extra = np.load("out/probe_extra_states.npz")["states"]
MN = float(np.linalg.norm(extra[:, BEST, :], axis=1).mean())

model, tok = H.load_model()

# ---------- step 1: capture layer-21 states for bench items, label by base action ----------
base = [json.loads(l) for l in open("out/bench_base.jsonl")]
KDG = "refs/kdg/raw_data"
items = []
for domain in ["math_arithmetic_union", "truthfulqa"]:
    for split, lab in [("necessary_all", 1), ("unnecessary_all", 0)]:
        for it in json.load(open(f"{KDG}/{domain}/Qwen3-4B/{split}.json")):
            hit = [r for r in base if r["id"] == it["id"] and r["bench"] == "kdg"]
            if hit:
                items.append((it, hit[0]["action"]))
print(f"capture pool: {len(items)} items", flush=True)

states, acts = [], []
for i, (it, act) in enumerate(items):
    text = tok.apply_chat_template(it["history"], tokenize=False,
                                   add_generation_prompt=True, tools=it["function"])
    if len(tok(text)["input_ids"]) > 1200:
        continue
    with torch.no_grad():
        inp = tok(text, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True)
    h = out.hidden_states[BEST][0, -1, :].float().cpu().numpy()
    states.append(h); acts.append(act)
    if i % 100 == 0:
        print(f"capture [{i}/{len(items)}]", flush=True)

S = np.stack(states); A = np.array(acts)
print(f"captured {S.shape} | call rate in capture {A.mean():.3f}", flush=True)
np.savez("out/dir_capture.npz", states=S, acts=A)

# ---------- step 2: directions ----------
h1m = S[A == 1].mean(0); h0m = S[A == 0].mean(0)
w_act = (h1m - h0m).astype(np.float32)
w_act = w_act / np.linalg.norm(w_act)
cos = float(w_act @ w_probe)
print(f"cos(probe, mean-diff) = {cos:.3f}", flush=True)
# separability check: project states on each direction, AUROC-ish for actions
from scipy import stats
pa = S @ w_act; pp = S @ w_probe
print(f"mean-diff sep: call {pa[A==1].mean():.2f} vs nocall {pa[A==0].mean():.2f}", flush=True)
print(f"probe-dir sep: call {pp[A==1].mean():.2f} vs nocall {pp[A==0].mean():.2f}", flush=True)

# ---------- step 3: steering comparison ----------
_vec = [None]
def hook(module, inputs, out):
    if _vec[0] is None:
        return None
    h = out[0] if isinstance(out, tuple) else out
    h = h + _vec[0]
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
model.model.layers[BEST - 1].register_forward_hook(hook)

def set_steer(w, sign, alpha):
    if alpha == 0:
        _vec[0] = None
    else:
        _vec[0] = torch.tensor(sign * alpha * MN * w, dtype=torch.bfloat16,
                               device='cuda')[None, None, :]

w_hyb = (w_probe + w_act) / 2
w_hyb = w_hyb / np.linalg.norm(w_hyb)
DIRECTIONS = {"probe": w_probe, "meandiff": w_act, "hybrid": w_hyb}

# testbeds: 40 arith-unnecessary (the failure mode) + 40 arith-necessary (damage check)
random.seed(7)
nec = json.load(open(f"{KDG}/math_arithmetic_union/Qwen3-4B/necessary_all.json"))
random.shuffle(nec)
random.seed(7)
unn = json.load(open(f"{KDG}/math_arithmetic_union/Qwen3-4B/unnecessary_all.json"))
random.shuffle(unn)

def prep(pool, n):
    out = []
    for it in pool:
        t = tok.apply_chat_template(it["history"], tokenize=False,
                                    add_generation_prompt=True, tools=it["function"])
        if len(tok(t)["input_ids"]) <= 1200:
            out.append(t)
        if len(out) >= n:
            break
    return out

t_unn = prep(unn, 40)   # should NOT call; base ~always calls -> steer -w, count flips to direct
t_nec = prep(nec, 40)   # SHOULD call; damage check: steer -w, how many correct calls survive

results = {}
for dname, w in DIRECTIONS.items():
    for alpha in [1.0, 1.5]:
        flips, coh = 0, 0
        for t in t_unn:
            set_steer(w, -1, alpha)
            o = H.gen(model, tok, t, n=1, temp=0, max_new=96)[0]
            called = ("<tool_call>" in o or "<tool>" in o)
            if not called:
                flips += 1
                if "\boxed" in o:
                    coh += 1
        survive = 0
        for t in t_nec:
            set_steer(w, -1, alpha)
            o = H.gen(model, tok, t, n=1, temp=0, max_new=96)[0]
            if "<tool_call>" in o or "<tool>" in o:
                survive += 1
        results[(dname, alpha)] = (flips, coh, survive)
        print(f"{dname} a={alpha}: unn-flip {flips}/40 (boxed {coh}) | nec-survive {survive}/40",
              flush=True)

set_steer(None, 0, 0)
json.dump({f"{d}|{a}": v for (d, a), v in results.items()},
          open("out/dir_compare.json", "w"))
print("DONE")
