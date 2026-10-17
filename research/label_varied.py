"""Empirical necessity labels for the 28 'varied' local prompts (action_var.json).

Same protocol as gen_labels.py: k=4 rollouts WITHOUT tools, necessity=1 if
success rate < 0.5. Needed because these prompts were generated on the fly
in action_var.py and never got labels.
Output: out/labels_varied.jsonl
"""
import json

import harness as H

K = 4
av = [it for it in json.load(open("out/action_var.json")) if it["varied"]]
model, tok = H.load_model()

out = []
for i, it in enumerate(av):
    text = H.chat_text(tok, it["q"], tools=False)
    preds = H.gen(model, tok, text, n=K, temp=0.7, max_new=320)
    sr = sum(H.correct(p, it) for p in preds) / K
    nec = 1 if sr < 0.5 else 0
    out.append({"q": it["q"], "answer": it["answer"], "kind": it["kind"],
                "success_rate": sr, "necessity": nec})
    print(f"[{i+1}/{len(av)}] sr={sr:.2f} nec={nec} | {it['q'][:55]}",
          flush=True)

with open("out/labels_varied.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print("saved out/labels_varied.jsonl")
