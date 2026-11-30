"""Before/after steering visualization.

For a sample of arith items, compute the per-layer decision gap curve twice:
  baseline (no steer)      — model calls
  steered (alpha=1.0, layer 21, suppress) — model often flips to manual math

Output: out/before_after.png
  A. mean gap curves baseline vs steered (where the decision flips)
  B. same for one example item, annotated
"""
import json
import random
import pickle
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"

_p = pickle.load(open("out/probe_mix.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]
w_raw = (CLF.coef_[0] / SCALER.scale_).astype(np.float32)
w_hat = w_raw / np.linalg.norm(w_raw)
extra = np.load("out/probe_extra_states.npz")["states"]
MN = float(np.linalg.norm(extra[:, BEST, :], axis=1).mean())

model, tok = H.load_model()
H.tok_global = tok
tc_id = tok.convert_tokens_to_ids("<tool_call>")

_state = {"on": False}


def hook(module, inputs, out):
    if not _state["on"]:
        return None
    v = torch.tensor(-1.0 * 1.0 * MN * w_hat, dtype=torch.bfloat16,
                     device="cuda")[None, None, :]
    h = out[0] if isinstance(out, tuple) else out
    h = h + v
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


model.model.layers[BEST - 1].register_forward_hook(hook)

nec = json.load(open(f"{KDG}/math_arithmetic_union/Qwen3-4B/necessary_all.json"))
random.shuffle(nec)
items = []
for it in nec[:150]:
    text = tok.apply_chat_template(it["history"], tokenize=False,
                                   add_generation_prompt=True, tools=it["function"])
    if len(tok(text)["input_ids"]) <= 1200:
        items.append(text)
items = items[:12]
print(f"{len(items)} arith items", flush=True)


@torch.no_grad()
def gap_curve(text):
    inputs = tok(text, return_tensors="pt").to("cuda")
    out = model(**inputs, output_hidden_states=True)
    norm, head = model.model.norm, model.lm_head
    gaps = []
    nentries = len(out.hidden_states)
    for idx, h in enumerate(out.hidden_states):
        x = h[0, -1].unsqueeze(0)
        # final hidden-state entry is already post-norm in transformers
        x = x if idx == nentries - 1 else norm(x)
        logits = head(x).float()[0]
        lp = torch.log_softmax(logits, dim=-1)
        tc = lp[tc_id].item()
        m = lp.clone()
        m[tc_id] = -1e9
        gaps.append(tc - m.max().item())
    return np.array(gaps)


base_curves, steer_curves = [], []
actions = []
for k, t in enumerate(items):
    _state["on"] = False
    gb = gap_curve(t)
    _state["on"] = True
    gs = gap_curve(t)
    # actual behavior check with short gen
    _state["on"] = False
    ob = H.gen(model, tok, t, n=1, temp=0, max_new=24)[0]
    _state["on"] = True
    os_ = H.gen(model, tok, t, n=1, temp=0, max_new=24)[0]
    base_curves.append(gb)
    steer_curves.append(gs)
    actions.append({"base_call": "<tool_call>" in ob, "steer_call": "<tool_call>" in os_})
    print(f"  {k+1}/{len(items)} base_call={'<tool_call>' in ob} steer_call={'<tool_call>' in os_}", flush=True)

_state["on"] = False
json.dump({"base": [b.tolist() for b in base_curves],
           "steer": [s.tolist() for s in steer_curves],
           "actions": actions}, open("out/before_after.json", "w"))

B = np.array(base_curves)
St = np.array(steer_curves)
L = B.shape[1]
x = np.arange(L)
flipped = sum(1 for a in actions if a["base_call"] and not a["steer_call"])
print(f"flipped call->manual: {flipped}/{len(items)}")

fig, ax = plt.subplots(figsize=(11, 5), dpi=130)
fig.patch.set_facecolor("#1a1a1a")
ax.set_facecolor("#1a1a1a")
ax.plot(x, B.mean(0), color="#ff5a5a", lw=2.5, label="BEFORE steering (model calls)")
ax.plot(x, St.mean(0), color="#4a9eff", lw=2.5, label="AFTER steering at layer 21")
for arr, c in [(B, "#ff5a5a"), (St, "#4a9eff")]:
    ax.fill_between(x, arr.mean(0) - arr.std(0) / np.sqrt(len(arr)),
                    arr.mean(0) + arr.std(0) / np.sqrt(len(arr)), color=c, alpha=0.15)
ax.axhline(0, color="#777", ls="--", lw=1)
ax.axvline(21, color="#888", ls=":", lw=1)
ax.annotate("steering applied\nat layer 21", xy=(21, ax.get_ylim()[1] * 0.9),
            color="#aaa", fontsize=8, ha="center")
ax.set_xlabel("layer", color="white")
ax.set_ylabel("logit gap  logP(<tool_call>) - logP(best alt)", color="white")
ax.set_title(f"before vs after steering — mean over {len(items)} arith items "
             f"({flipped} flipped to manual computation)", color="white", fontsize=10)
ax.tick_params(colors="white")
ax.legend(facecolor="#222", labelcolor="white")
ax.grid(alpha=0.2, color="#888")
for s in ax.spines.values():
    s.set_color("#555")
plt.tight_layout()
plt.savefig("out/before_after.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
print("png -> out/before_after.png")
