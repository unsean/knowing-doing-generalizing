"""Generate model-adaptive necessity labels: run each item k times WITHOUT tools.
necessity=1 if empirical success rate < 0.5 (model can't reliably solve alone)."""
import json
import harness as H

K = 4
items = [json.loads(l) for l in open("out/items.jsonl", encoding="utf-8")]
model, tok = H.load_model()

out = []
for i, it in enumerate(items):
    text = H.chat_text(tok, it["q"], tools=False)
    preds = H.gen(model, tok, text, n=K, temp=0.7, max_new=320)
    n_corr = sum(H.correct(p, it) for p in preds)
    sr = n_corr / K
    nec = 1 if sr < 0.5 else 0
    out.append({**it, "success_rate": sr, "necessity": nec, "preds": preds})
    if i % 10 == 0:
        print(f"[{i}/{len(items)}] {it['id']} sr={sr:.2f} nec={nec} | {it['q'][:50]}", flush=True)
        with open("out/labels.jsonl", "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")

with open("out/labels.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")

from collections import Counter
print("necessity by domain:")
for d in sorted(set(r["domain"] for r in out)):
    sub = [r for r in out if r["domain"] == d]
    print(f"  {d}: nec={sum(r['necessity'] for r in sub)}/{len(sub)}")
print("done")
