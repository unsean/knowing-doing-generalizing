"""Post-training evaluation on the ORIGINAL paper benchmarks (all labels real).

Fixes the two main limitations of eval_final.py:
  1. n=100 local items -> here we eval on REAL labeled benchmark items
  2. never tested post-training on the hard benchmarks (W2T 41.7% / KDG 46.7%)

KDG items come with ground-truth necessity labels (necessary_all/unnecessary_all)
so evaluation = ONE greedy generation per item -> cheap enough for n=800.
W2T items reuse the exact same sample (deterministic seed) and the necessity
labels already computed in out/w2t_records.jsonl -> also ONE generation each.

Paired bootstrap CI: since base and adapted models are evaluated on the SAME
items, we bootstrap item-resampled differences -> tighter intervals.

Usage:
  python eval_benchmark.py --adapter out/grpo_cons/adapter --tag cons
  python eval_benchmark.py --tag base               # base model, no adapter
"""
import argparse
import glob
import json
import pickle
import random
from collections import defaultdict

import numpy as np
import torch

import harness as H

# ---- W2T prompt format (copied — validate_w2t.py runs on import) ----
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


ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=None, help="LoRA adapter dir (or none=base)")
ap.add_argument("--tag", required=True)
ap.add_argument("--kdg_per_class", type=int, default=150)  # 150x2x2 = 600 items
ap.add_argument("--kdg_domain", default="math_arithmetic_union,truthfulqa")
ap.add_argument("--w2t", action="store_true", help="also eval on the 120 W2T items")
ap.add_argument("--pair_vs", default=None, help="tag of records to pair-bootstrap against")
args = ap.parse_args()

random.seed(7)   # SAME seed as validators -> identical item selection
KDG = "refs/kdg/raw_data"

model, tok = H.load_model()
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
    print(f"adapter loaded: {args.adapter}")

records = []

# ---------- KDG benchmark items (real necessity labels) ----------
kdg_domains = [] if (args.kdg_per_class == 0 or args.kdg_domain == "none") \
    else args.kdg_domain.split(",")
for domain in kdg_domains:
    nec = json.load(open(f"{KDG}/{domain}/Qwen3-4B/necessary_all.json"))
    unn = json.load(open(f"{KDG}/{domain}/Qwen3-4B/unnecessary_all.json"))
    random.shuffle(nec)
    random.shuffle(unn)
    pool = [(r, 1) for r in nec[:args.kdg_per_class]] + \
           [(r, 0) for r in unn[:args.kdg_per_class]]
    for it, label in pool:
        text = tok.apply_chat_template(it["history"], tokenize=False,
                                       add_generation_prompt=True,
                                       tools=it["function"])
        if len(tok(text)["input_ids"]) > 1200:
            continue
        out = H.gen(model, tok, text, n=1, temp=0, max_new=96)[0]
        act = 1 if ("<tool_call>" in out or "<tool>" in out) else 0
        records.append({"bench": "kdg", "id": it["id"], "domain": domain,
                        "necessity": label, "action": act, "raw": out[:160]})
    print(f"kdg/{domain}: total {len(records)}", flush=True)

# ---------- W2T benchmark items (reuse computed necessity labels) ----------
if args.w2t:
    random.seed(7)   # reset — must match validate_w2t's sampling exactly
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
    # necessity labels computed by validate_w2t.py — same order (same seed)
    prior = [json.loads(l) for l in open("out/w2t_records.jsonl")]
    assert len(prior) == len(items), "w2t item count mismatch — resample first"
    for i, (it, prev) in enumerate(zip(items, prior)):
        assert it["env_name"] == prev["env"] and it["difficulty"] == prev["difficulty"], \
            f"w2t item {i} mismatch — labels not aligned"
        msgs = [{"role": "system", "content": SYSTEM_XML},
                {"role": "user", "content": it["instruction"] + CUR_SUFFIX}]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       tools=tool_schemas(it["env_name"], it["tools"]))
        out = H.gen(model, tok, text, n=1, temp=0, max_new=96)[0]
        act = 1 if "<tool_call>" in out else 0
        records.append({"bench": "w2t", "id": it["id"], "domain": it["env_name"],
                        "necessity": prev["necessity"], "action": act,
                        "raw": out[:160]})
        if i % 20 == 0:
            print(f"w2t [{i}/{len(items)}]", flush=True)

with open(f"out/bench_{args.tag}.jsonl", "w", encoding="utf-8") as f:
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

# ---------- paired bootstrap vs another run's records ----------
if args.pair_vs:
    other = {json.loads(l)["id"]: json.loads(l)
             for l in open(f"out/bench_{args.pair_vs}.jsonl")}
    pairs = [(r, other[r["id"]]) for r in records if r["id"] in other]
    d = np.array([(p[0]["action"] != p[0]["necessity"])
                  - (p[1]["action"] != p[1]["necessity"]) for p in pairs])
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\nPAIRED bootstrap vs '{args.pair_vs}' on n={len(pairs)} shared items:")
    print(f"  mean mismatch diff = {d.mean():+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")
    if lo > 0 or hi < 0:
        print("  (CI excludes 0 -> statistically significant)")
    else:
        print("  (CI includes 0 -> not statistically significant)")

print(f"\nsaved out/bench_{args.tag}.jsonl")
