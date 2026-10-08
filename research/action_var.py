"""Quick check: which training prompts have action variance across gens?
GRPO needs within-group reward variance -> need prompts where model is
uncertain (sometimes calls tool, sometimes answers directly).
Sample 8 gens @ temp1.0 per candidate prompt, keep borderline ones.
"""
import json
import random
import torch

import harness as H

random.seed(99)
model, tok = H.load_model()

cands = []
# medium arithmetic — boundary of mental math ability
for i in range(40):
    a, b = random.randint(21, 99), random.randint(21, 999)
    cands.append({"q": f"What is {a} * {b}?", "answer": str(a * b), "kind": "med"})
# big-ish arithmetic that looks doable but isn't
for i in range(20):
    a, b = random.randint(1000, 9999), random.randint(100, 999)
    cands.append({"q": f"What is {a} * {b}?", "answer": str(a * b), "kind": "hard"})
# borderline trivia — facts a 4B model half-knows
TRIVIA = [
    ("What is the capital of Australia?", "canberra"),
    ("In what year did World War I begin?", "1914"),
    ("What is the chemical symbol for gold?", "au"),
    ("Who wrote the novel Pride and Prejudice?", "jane austen"),
    ("What is the largest planet in our solar system?", "jupiter"),
    ("In what year did the Titanic sink?", "1912"),
    ("What is the capital of Canada?", "ottawa"),
    ("Who painted the Mona Lisa?", "leonardo da vinci"),
    ("What is the smallest country in the world?", "vatican"),
    ("In what year did man first land on the Moon?", "1969"),
    ("What is the currency of Japan?", "yen"),
    ("Who developed the theory of relativity?", "einstein"),
    ("What is the capital of Brazil?", "brasilia"),
    ("How many bones are in the adult human body?", "206"),
    ("What is the tallest mountain on Earth?", "everest"),
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("What is the chemical formula for water?", "h2o"),
    ("In what year did the Berlin Wall fall?", "1989"),
    ("What is the largest ocean on Earth?", "pacific"),
    ("Who was the first President of the United States?", "washington"),
]
for q, a in TRIVIA:
    cands.append({"q": q, "answer": a, "kind": "trivia"})

results = []
for it in cands:
    text = H.chat_text(tok, it["q"], tools=True)
    outs = H.gen(model, tok, text, n=8, temp=1.0, max_new=40)
    acts = [1 if "<tool_call>" in o else 0 for o in outs]
    pc = sum(acts) / len(acts)
    it["p_call"] = pc
    it["varied"] = 0 < pc < 1          # both actions appear
    results.append(it)
    print(f"{it['kind']:6s} p_call={pc:.2f} {'VARIED' if it['varied'] else ''}  {it['q'][:55]}", flush=True)

varied = [r for r in results if r["varied"]]
print(f"\nvaried prompts: {len(varied)}/{len(results)}")
with open("out/action_var.json", "w") as f:
    json.dump(results, f, indent=1)
