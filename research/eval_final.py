"""Phase 3: evaluate a (possibly adapter-trained) model on held-out eval set.
For each item: greedy with-tool rollout -> action + correctness (executing tools).
If probe available: also measure belief vs action mismatch on this model's states.

Usage:
  python eval_final.py                       # base model
  python eval_final.py --adapter out/grpo_cons/adapter --tag trained
"""
import argparse
import json

import numpy as np
import torch

import harness as H

p = argparse.ArgumentParser()
p.add_argument("--adapter", type=str, default=None)
p.add_argument("--tag", type=str, default="base")
args = p.parse_args()

items = [json.loads(l) for l in open("out/eval_items.jsonl", encoding="utf-8")]
model, tok = H.load_model()
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
    print("loaded adapter:", args.adapter)

# probe trained on base-policy states (fixed measurement instrument)
try:
    import pickle
    with open("out/probe.pkl", "rb") as f:
        _p = pickle.load(f)
    BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]
    def probe_predict(sv):
        return int(CLF.predict(SCALER.transform(sv[None]))[0])
    probe = True
    print(f"probe loaded (layer {BEST})")
except FileNotFoundError:
    probe = False
    print("no probe found — action-only eval")

records = []
for i, it in enumerate(items):
    # 1) no-tool empirical success -> necessity label (k=4)
    text_nt = H.chat_text(tok, it["q"], tools=False)
    preds = H.gen(model, tok, text_nt, n=4, temp=0.7, max_new=200)
    sr = sum(H.correct(x, it) for x in preds) / 4
    nec = 1 if sr < 0.5 else 0

    # 2) with-tool decision + full rollout for correctness
    text_t = H.chat_text(tok, it["q"], tools=True)
    raw = H.gen(model, tok, text_t, n=1, temp=0, max_new=160)[0]
    call = H.parse_tool_call(raw)
    action = 1 if call else 0
    if call:
        res = H.run_tool(*call)
        try:
            corr = abs(float(res) - float(it["answer"])) < 1e-4
        except (ValueError, TypeError):
            corr = H.correct(res + " " + raw, it)
    else:
        corr = H.correct(raw, it)

    # 3) belief on THIS model's hidden state (measurement only)
    belief = None
    if probe:
        s = H.capture_states(model, tok, it["q"], tools=True)
        belief = probe_predict(s[BEST].numpy())

    records.append({"id": it["id"], "domain": it["domain"], "necessity": nec,
                    "success_rate": sr, "action": action, "correct": bool(corr),
                    "belief": belief, "raw": raw[:200]})
    if i % 10 == 0:
        print(f"[{i}/{len(items)}] nec={nec} act={action} corr={corr} belief={belief}", flush=True)
        with open(f"out/eval_{args.tag}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

with open(f"out/eval_{args.tag}.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

nec = np.array([r["necessity"] for r in records])
act = np.array([r["action"] for r in records])
cor = np.array([r["correct"] for r in records])
print(f"\n=== EVAL [{args.tag}] n={len(records)} ===")
print(f"accuracy            : {cor.mean():.3f}")
print(f"tool-call rate      : {act.mean():.3f}")
print(f"necessity rate      : {nec.mean():.3f}")
print(f"necessity-action err: {(nec != act).mean():.3f}")
tn = nec == 1
print(f"  missed-call rate  : {1 - act[tn].mean():.3f} (on needed)")
print(f"  overuse rate      : {act[~tn].mean():.3f} (on unneeded)")
print(f"  acc when needed   : {cor[tn].mean():.3f}")
print(f"  acc when unneeded : {cor[~tn].mean():.3f}")
if probe is not None:
    bel = np.array([r["belief"] for r in records])
    print(f"belief-action mism. : {(bel != act).mean():.3f}")
    print(f"belief vs necessity : {(bel != nec).mean():.3f}")
