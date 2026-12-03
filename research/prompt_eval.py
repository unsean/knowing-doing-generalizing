"""Fase 0: prompt-only intervention on KDG arithmetic.
Same 300 items as bench_base (guaranteed identical ids), 4 system-prompt variants.
Question: can pure instruction text move the saturated always-call prior?"""
import json
import sys
import harness as H

VARIANTS = {
    "p0_base": None,  # original system prompt — replication
    "p1_policy": (
        "You are a math assistant with access to a calculator tool. "
        "Use the calculator ONLY when the arithmetic is too difficult to solve reliably in your head. "
        "For simple calculations — small numbers, round numbers, or few steps — compute directly and respond with the numeric answer in \boxed{}. "
        "Do not call the calculator for easy problems."
    ),
    "p2_examples": (
        "You are a math assistant with access to a calculator tool. "
        "Use the calculator ONLY for difficult multi-step arithmetic. "
        "Examples that do NOT need the calculator: 450 * 63, 25 + 37, 100 * 8, 144 / 12. Solve these directly. "
        "Examples that DO need it: 4873 * 2951, or long chains like 90 * 445 + 791 + 89 - 803. "
        "Respond with the numeric answer in \boxed{}."
    ),
    "p3_decidefirst": (
        "You are a math assistant with access to a calculator tool. "
        "Before solving, silently judge: can I compute this reliably without a calculator? "
        "If yes, answer directly with the numeric answer in \boxed{} and do NOT use any tool. "
        "Only if the calculation is clearly too hard for mental arithmetic, call the calculator. "
        "Unnecessary calculator use is a mistake."
    ),
}

model, tok = H.load_model()

# exact same items as bench_base arith
base = [json.loads(l) for l in open("out/bench_base.jsonl")]
ids = {r["id"] for r in base if r["bench"] == "kdg" and r["domain"] == "math_arithmetic_union"}
nec = json.load(open("refs/kdg/raw_data/math_arithmetic_union/Qwen3-4B/necessary_all.json"))
unn = json.load(open("refs/kdg/raw_data/math_arithmetic_union/Qwen3-4B/unnecessary_all.json"))
pool = {}
for r in nec:
    if r["id"] in ids: pool[r["id"]] = (r, 1)
for r in unn:
    if r["id"] in ids: pool[r["id"]] = (r, 0)
print(f"items: {len(pool)}", flush=True)

out_f = open("out/prompt_eval.jsonl", "w")
for tag, sysoverride in VARIANTS.items():
    recs = []
    for i, (idv, (it, label)) in enumerate(sorted(pool.items())):
        hist = [dict(m) for m in it["history"]]
        if sysoverride is not None:
            hist[0]["content"] = sysoverride  # replace system prompt
        text = tok.apply_chat_template(hist, tokenize=False, add_generation_prompt=True, tools=it["function"])
        out = H.gen(model, tok, text, n=1, temp=0, max_new=96)[0]
        act = 1 if ("<tool_call>" in out or "<tool>" in out) else 0
        rec = {"variant": tag, "id": idv, "necessity": label, "action": act, "raw": out[:200]}
        recs.append(rec)
        out_f.write(json.dumps(rec) + "\n")
        if i % 60 == 0:
            print(f"{tag} [{i}/{len(pool)}]", flush=True)
    out_f.flush()
    import numpy as np
    y = np.array([r["necessity"] for r in recs]); a = np.array([r["action"] for r in recs])
    mm = (y != a).mean()
    print(f"[{tag}] mismatch {mm:.3f} | callrate {a.mean():.3f} | "
          f"missed {1 - a[y==1].mean():.3f} | overuse {a[y==0].mean():.3f}", flush=True)
out_f.close()
print("DONE")
