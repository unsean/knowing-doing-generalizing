"""With tools available: capture hidden states at decision point + the model's action.
Saves states.npz [N, n_layers+1, hidden] and actions.jsonl."""
import json
import numpy as np
import torch
import harness as H

items = [json.loads(l) for l in open("out/labels.jsonl", encoding="utf-8")]
model, tok = H.load_model()

states, rows = [], []
for i, it in enumerate(items):
    s = H.capture_states(model, tok, it["q"], tools=True)      # [L+1, H]
    action, raw = H.decide(model, tok, it["q"])                # greedy with-tool rollout
    states.append(s)
    rows.append({**{k: it[k] for k in ("id", "domain", "q", "answer", "necessity")},
                 "action": action, "raw": raw[:300]})
    if i % 10 == 0:
        print(f"[{i}/{len(items)}] {it['id']} nec={it['necessity']} act={action}", flush=True)
        np.savez("out/states.npz", states=torch.stack(states).numpy())
        with open("out/actions.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

np.savez("out/states.npz", states=torch.stack(states).numpy())
with open("out/actions.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("done", len(rows))
