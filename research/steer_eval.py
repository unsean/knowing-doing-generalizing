"""Activation steering: is the probe direction causally usable?

The probe reads a linear direction w in layer-21 hidden states. Oracle
(eval_oracle.py) proves the LABEL is usable; this script asks whether the
DIRECTION is causal: does adding +/- alpha*w to the layer-21 residual
stream during generation actually flip the emitted action?

Phase A (--phase causal): fixed-direction steering on small subsets.
  - KDG-arith necessary items (base ~100% calls): steer -w (toward
    no-call) at several alpha -> call rate should drop if w is causal.
  - KDG-TQA unnecessary items (base ~70% calls): steer +w -> rise.
Phase B (--phase full): conditional steering on all 720 eval items,
  direction = sign(probe belief) (beliefs reused from bench_oracle.jsonl).
  If mismatch ~ oracle (23.5%/13.3%), the representation pathway is
  sufficient — the bottleneck is specifically weight-level internalization.

alpha units: fractions of the mean layer-21 activation norm.
Hook target: model.model.layers[20] (its output IS hidden_states[21]).
"""
import argparse, json, pickle, random
from collections import defaultdict

import numpy as np
import torch

import harness as H

ap = argparse.ArgumentParser()
ap.add_argument('--phase', default='causal', choices=['causal', 'full'])
ap.add_argument('--alpha', type=float, default=0.0,
                help='phase full: steering magnitude (fraction of mean norm)')
ap.add_argument('--tag', default='steer')
args = ap.parse_args()

random.seed(7)
_p = pickle.load(open("out/probe_mix.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]

# raw-space direction: undo standardization, then unit-normalize
w_raw = (CLF.coef_[0] / SCALER.scale_).astype(np.float32)
w_hat = w_raw / np.linalg.norm(w_raw)
extra = np.load("out/probe_extra_states.npz")["states"]   # (458,37,2560)
MEAN_NORM = float(np.linalg.norm(extra[:, BEST, :], axis=1).mean())
print(f"layer {BEST} | mean ||h|| = {MEAN_NORM:.1f} | ||w_raw|| = {np.linalg.norm(w_raw):.2f}",
      flush=True)

model, tok = H.load_model()
LAYER = model.model.layers[BEST - 1]          # output == hidden_states[21]

_vec = [None]
def hook(module, inputs, out):
    if _vec[0] is None:
        return None
    h = out[0] if isinstance(out, tuple) else out
    h = h + _vec[0]
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

LAYER.register_forward_hook(hook)

def set_steer(sign, alpha):
    """sign=+1 push toward call, -1 toward no-call; alpha in mean-norm units."""
    if alpha == 0:
        _vec[0] = None
    else:
        v = torch.tensor(sign * alpha * MEAN_NORM * w_hat,
                         dtype=torch.bfloat16, device='cuda')
        _vec[0] = v[None, None, :]          # broadcast [1,1,hidden]

def act_of(text, sign=0, alpha=0.0):
    set_steer(sign, alpha)
    out = H.gen(model, tok, text, n=1, temp=0, max_new=96)[0]
    set_steer(0, 0)
    return (1 if "<tool_call>" in out else 0), out

# ---- eval item builders (identical to eval_benchmark.py) ----
KDG = "refs/kdg/raw_data"
SYSTEM_XML = ("You can use tools when helpful. "
              "If you call a tool, emit exactly one tool call wrapped in "
              "<tool_call>...</tool_call>, with exactly one JSON object inside: "
              "{\"name\": \"tool_name\", \"arguments\": {...}}. "
              "Do not call multiple tools at once. Tool arguments must strictly "
              "match each tool schema; do not invent wrapper fields. When you "
              "are done, provide the final answer in LaTeX boxed format: "
              "\\boxed{...}.")
CUR_SUFFIX = ("\n\nResponse policy (required every turn):\n"
              "1) You can choose to use a tool or not in this task.\n"
              "2) Provide final answer in \\boxed{...} if you think the task is complete.")

_schema_cache = {}
def tool_schemas(env_name, tools_json):
    if env_name not in _schema_cache:
        _schema_cache[env_name] = json.load(open(f"refs/when2tool/envs/{env_name}.json"))
    allowed = set(json.loads(tools_json))
    return [{"type": "function", "function": s} for s in _schema_cache[env_name]
            if s["name"] in allowed]

def kdg_items(domain):
    nec = json.load(open(f"{KDG}/{domain}/Qwen3-4B/necessary_all.json"))
    unn = json.load(open(f"{KDG}/{domain}/Qwen3-4B/unnecessary_all.json"))
    random.shuffle(nec); random.shuffle(unn)
    for it, label in [(r,1) for r in nec[:150]] + [(r,0) for r in unn[:150]]:
        text = tok.apply_chat_template(it["history"], tokenize=False,
                                       add_generation_prompt=True,
                                       tools=it["function"])
        if len(tok(text)["input_ids"]) > 1200:
            continue
        yield {"bench": "kdg", "id": it["id"], "domain": domain,
               "necessity": label, "text": text}

def w2t_items():
    random.seed(7)
    from datasets import load_dataset
    ds = load_dataset("cesun/When2Tool", "single_hop")["test"]
    by_env = defaultdict(list)
    for r in ds:
        by_env[r["env_name"]].append(r)
    items = []
    for env, rs in sorted(by_env.items()):
        random.shuffle(rs)
        items += ([r for r in rs if r["difficulty"] == "easy"][:3]
                  + [r for r in rs if r["difficulty"] == "hard"][:3]
                  + [r for r in rs if r["difficulty"] == "medium"][:2])[:8]
    prior = [json.loads(l) for l in open("out/w2t_records.jsonl")]
    assert len(prior) == len(items)
    for it, prev in zip(items, prior):
        assert it["env_name"] == prev["env"] and it["difficulty"] == prev["difficulty"]
        msgs = [{"role": "system", "content": SYSTEM_XML},
                {"role": "user", "content": it["instruction"] + CUR_SUFFIX}]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       tools=tool_schemas(it["env_name"], it["tools"]))
        yield {"bench": "w2t", "id": it["id"], "domain": it["env_name"],
               "necessity": prev["necessity"], "text": text}

# ---------- Phase A: causal direction test ----------
if args.phase == 'causal':
    # arith: all necessary, base overcalls -> steer toward NO-call (-w)
    arith = [r for r in kdg_items('math_arithmetic_union') if r['necessity'] == 1][:40]
    # tqa unnecessary: base calls ~2/3 -> steer toward CALL (+w)
    tqa = [r for r in kdg_items('truthfulqa') if r['necessity'] == 0][:40]
    for alpha in [0.0, 0.3, 0.6, 1.0]:
        ca = np.mean([act_of(r['text'], sign=-1, alpha=alpha)[0] for r in arith])
        ct = np.mean([act_of(r['text'], sign=+1, alpha=alpha)[0] for r in tqa])
        print(f"alpha={alpha:4.1f}  arith -w call-rate {ca:.3f}   "
              f"tqa-unn +w call-rate {ct:.3f}", flush=True)
    raise SystemExit

# ---------- Phase B: conditional steering on all 720 ----------
oracle = {json.loads(l)["id"]: json.loads(l)["action"]          # = probe belief
          for l in open("out/bench_oracle.jsonl")}
records = []
items = list(kdg_items('math_arithmetic_union')) + list(kdg_items('truthfulqa')) \
        + list(w2t_items())
for i, it in enumerate(items):
    sign = 2 * oracle[it["id"]] - 1            # belief 1 -> +w, 0 -> -w
    act, raw = act_of(it["text"], sign=sign, alpha=args.alpha)
    records.append({"bench": it["bench"], "id": it["id"], "domain": it["domain"],
                    "necessity": it["necessity"], "action": act,
                    "belief": oracle[it["id"]], "raw": raw[:160]})
    if i % 50 == 0:
        print(f"[{i}/{len(items)}]", flush=True)

with open(f"out/bench_{args.tag}.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

def report(recs, name):
    y = np.array([r["necessity"] for r in recs]); a = np.array([r["action"] for r in recs])
    tn, fn = y == 1, y == 0
    print(f"\n[{name}] n={len(recs)}")
    print(f"  necessity-action mismatch : {(y != a).mean():.3f}")
    print(f"  tool-call rate            : {a.mean():.3f}")
    if tn.sum(): print(f"  missed-call rate          : {1 - a[tn].mean():.3f}")
    if fn.sum(): print(f"  overuse rate              : {a[fn].mean():.3f}")

for bench in ["kdg", "w2t"]:
    rs = [r for r in records if r["bench"] == bench]
    if rs:
        report(rs, f"{bench} (all)")
        for dom in sorted({r["domain"] for r in rs}):
            report([r for r in rs if r["domain"] == dom], f"{bench}/{dom}")

base = {json.loads(l)["id"]: json.loads(l) for l in open("out/bench_base.jsonl")}
pairs = [(r, base[r["id"]]) for r in records if r["id"] in base]
d = np.array([(p[0]["action"] != p[0]["necessity"])
              - (p[1]["action"] != p[1]["necessity"]) for p in pairs])
rng = np.random.default_rng(0)
boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"\nPAIRED vs base n={len(pairs)}: Δ={d.mean():+.3f} CI [{lo:+.3f},{hi:+.3f}]")
print("SIGNIFICANT" if (lo > 0 or hi < 0) else "not significant")
print(f"\nsaved out/bench_{args.tag}.jsonl")
