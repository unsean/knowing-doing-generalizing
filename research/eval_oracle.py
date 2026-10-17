"""Oracle ceiling: route the action directly from the probe belief.

No training, no generation sampling noise — for each eval item we read the
layer-21 hidden state at the decision point, apply probe_mix, and set the
action = predicted belief. The resulting necessity-action mismatch is the
FLOOR for any belief-consistent policy on these exact items (paired).

Interpretation: this is a diagnostic bound, not a deployable method — it
needs the probe (and hidden states) at inference. It answers: "is the
decoded boundary usable at all?" If oracle mismatch << every trained
variant, the signal exists and is actionable; the failure is purely in
internalizing it into the policy.

Leakage check: probe_mix was trained on held-out slices only
(KDG nec/unn[150:250], W2T non-eval ids) — none of these items appear here.
"""
import json
import pickle
import random
from collections import defaultdict

import numpy as np
import torch

import harness as H

# ---- same prompt formats / item selection as eval_benchmark.py ----
SYSTEM_XML = (
    "You can use tools when helpful. "
    "If you call a tool, emit exactly one tool call wrapped in <tool_call>...</tool_call>, "
    "with exactly one JSON object inside: {\"name\": \"tool_name\", \"arguments\": {...}}. "
    "Do not call multiple tools at once. "
    "Tool arguments must strictly match each tool schema; do not invent wrapper fields. "
    "When you are done, provide the final answer in LaTeX boxed format: \\boxed{...}."
)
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

random.seed(7)   # identical to eval_benchmark.py
KDG = "refs/kdg/raw_data"

_p = pickle.load(open("out/probe_mix.pkl", "rb"))
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]

model, tok = H.load_model()

def belief_of(text):
    inp = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        hs = model(**inp, output_hidden_states=True).hidden_states
    s = hs[BEST][0, -1].float().cpu().numpy()
    return int(CLF.predict(SCALER.transform(s[None]))[0])

records = []

# ---------- KDG (600 eval items) ----------
for domain in ["math_arithmetic_union", "truthfulqa"]:
    nec = json.load(open(f"{KDG}/{domain}/Qwen3-4B/necessary_all.json"))
    unn = json.load(open(f"{KDG}/{domain}/Qwen3-4B/unnecessary_all.json"))
    random.shuffle(nec)
    random.shuffle(unn)
    pool = [(r, 1) for r in nec[:150]] + [(r, 0) for r in unn[:150]]
    for it, label in pool:
        text = tok.apply_chat_template(it["history"], tokenize=False,
                                       add_generation_prompt=True,
                                       tools=it["function"])
        if len(tok(text)["input_ids"]) > 1200:
            continue
        act = belief_of(text)
        records.append({"bench": "kdg", "id": it["id"], "domain": domain,
                        "necessity": label, "action": act, "raw": "<oracle>"})
    print(f"kdg/{domain}: total {len(records)}", flush=True)

# ---------- W2T (120 eval items) ----------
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
assert len(prior) == len(items), "w2t item count mismatch"
for i, (it, prev) in enumerate(zip(items, prior)):
    assert it["env_name"] == prev["env"] and it["difficulty"] == prev["difficulty"]
    msgs = [{"role": "system", "content": SYSTEM_XML},
            {"role": "user", "content": it["instruction"] + CUR_SUFFIX}]
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True,
                                   tools=tool_schemas(it["env_name"], it["tools"]))
    act = belief_of(text)
    records.append({"bench": "w2t", "id": it["id"], "domain": it["env_name"],
                    "necessity": prev["necessity"], "action": act,
                    "raw": "<oracle>"})
    if i % 20 == 0:
        print(f"w2t [{i}/{len(items)}]", flush=True)

with open("out/bench_oracle.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

# ---------- metrics ----------
def report(recs, name):
    y = np.array([r["necessity"] for r in recs])
    a = np.array([r["action"] for r in recs])
    tn, fn = y == 1, y == 0
    print(f"\n[{name}] n={len(recs)}")
    print(f"  necessity-action mismatch : {(y != a).mean():.3f}")
    print(f"  tool-call rate            : {a.mean():.3f}")
    if tn.sum():
        print(f"  missed-call rate          : {1 - a[tn].mean():.3f}")
    if fn.sum():
        print(f"  overuse rate              : {a[fn].mean():.3f}")
    return (y != a).mean()

for bench in ["kdg", "w2t"]:
    rs = [r for r in records if r["bench"] == bench]
    if rs:
        report(rs, f"{bench} (all)")
        for dom in sorted({r["domain"] for r in rs}):
            report([r for r in rs if r["domain"] == dom], f"{bench}/{dom}")

# ---------- paired bootstrap vs base ----------
base = {json.loads(l)["id"]: json.loads(l)
        for l in open("out/bench_base.jsonl")}
pairs = [(r, base[r["id"]]) for r in records if r["id"] in base]
d = np.array([(p[0]["action"] != p[0]["necessity"])
              - (p[1]["action"] != p[1]["necessity"]) for p in pairs])
rng = np.random.default_rng(0)
boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"\nPAIRED bootstrap vs 'base' on n={len(pairs)} shared items:")
print(f"  mean mismatch diff = {d.mean():+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")
print("  (CI excludes 0 -> statistically significant)" if (lo > 0 or hi < 0)
      else "  (CI includes 0 -> not statistically significant)")

print("\nsaved out/bench_oracle.jsonl")
