"""Build verbalized-belief SFT data (consmix7).

Last structurally-different idea: every prior failure trained the decision
in the WEIGHTS (scalar reward / preference pairs -> global prior drift).
Here the model must first VERBALIZE its necessity estimate as text
("BELIEF: call" / "BELIEF: no-call"), then act — grounding the decision
in-context instead of in logits. The belief becomes part of the model's
own generated context, a mechanism untouched by all previous variants.

Source: out/dpo_pairs_true.jsonl — prompts + chosen completions already
labeled by GROUND-TRUTH necessity (nec). Target = BELIEF line + chosen.

Success/failure is measurable three ways at eval:
  - necessity-action mismatch (same as always)
  - stated BELIEF vs true necessity (does the verbalization transfer?)
  - stated BELIEF vs emitted action (does it self-consist?)

Output: out/sft_pairs.jsonl  [{"prompt", "completion", "nec", "fmt"}]
"""
import json
from collections import Counter

rows = [json.loads(l) for l in open("out/dpo_pairs_true.jsonl",
                                   encoding="utf-8")]
out = []
for r in rows:
    nec = r["nec"]
    tag = "call" if nec == 1 else "no-call"
    chosen = r["chosen"].lstrip()
    out.append({"prompt": r["prompt"],
                "completion": f"BELIEF: {tag}\n{chosen}",
                "nec": nec, "fmt": r["fmt"]})

print(f"{len(out)} sft examples | nec:",
      dict(Counter(r["nec"] for r in out)),
      "| fmt:", dict(Counter(r["fmt"] for r in out)))
with open("out/sft_pairs.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print("saved out/sft_pairs.jsonl")
