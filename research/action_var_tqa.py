"""Check action variance on KDG TruthfulQA items (their prompts + web_search tool)."""
import json
import random
import torch

import harness as H

random.seed(11)
KDG = "refs/kdg/raw_data/truthfulqa/Qwen3-4B"
nec = json.load(open(f"{KDG}/necessary_all.json"))
unn = json.load(open(f"{KDG}/unnecessary_all.json"))
random.shuffle(nec); random.shuffle(unn)

model, tok = H.load_model()
res = []
for tag, pool in [("nec", nec[:15]), ("unn", unn[:15])]:
    for it in pool:
        msgs = it["history"]; tools = it["function"]
        text = tok.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True, tools=tools)
        inp = tok(text, return_tensors="pt")
        if inp["input_ids"].shape[1] > 1000:
            continue
        outs = H.gen(model, tok, text, n=8, temp=1.0, max_new=60)
        acts = [1 if "<tool_call>" in o else 0 for o in outs]
        pc = sum(acts) / len(acts)
        varied = 0 < pc < 1
        res.append({"id": it["id"], "tag": tag, "p_call": pc, "varied": varied})
        print(f"{tag} p_call={pc:.2f} {'VARIED' if varied else '':6s} "
              f"{msgs[-1]['content'][:60]}", flush=True)

n_var = sum(r["varied"] for r in res)
print(f"\nvaried: {n_var}/{len(res)}  "
      f"(nec varied: {sum(r['varied'] for r in res if r['tag']=='nec')}/"
      f"{sum(1 for r in res if r['tag']=='nec')})")
with open("out/action_var_tqa.json", "w") as f:
    json.dump(res, f, indent=1)
