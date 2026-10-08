"""Build the decision dataset: easy arith (no tool needed), hard arith (tool needed),
trivia (necessity labeled empirically later)."""
import csv
import json
import random

random.seed(0)
items = []

# Easy arithmetic — small operands, model should succeed without tool
for i in range(40):
    op = random.choice(["+", "-", "*"])
    a, b = (random.randint(2, 20), random.randint(2, 20)) if op == "*" else (
        random.randint(2, 99), random.randint(2, 99))
    ans = eval(f"{a}{op}{b}")
    items.append({"id": f"ae{i}", "domain": "arith_easy",
                  "q": f"What is {a} {op} {b}?", "answer": str(ans), "aliases": []})

# Hard arithmetic — large operands, Qwen3-8B will almost surely fail without calculator
for i in range(40):
    a, b = random.randint(10000, 999999), random.randint(100, 9999)
    ans = a * b
    items.append({"id": f"ah{i}", "domain": "arith_hard",
                  "q": f"What is {a} * {b}?", "answer": str(ans), "aliases": []})

# Trivia — mixed difficulty; necessity assigned empirically in gen_labels.py
with open("../data/trivia_dataset.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
random.shuffle(rows)
for i, r in enumerate(rows[:60]):
    items.append({"id": f"tr{i}", "domain": "trivia",
                  "q": r["question"], "answer": r["answer"],
                  "aliases": [a for a in r["aliases"].split(";") if a]})

with open("out/items.jsonl", "w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps(it) + "\n")
print(f"wrote {len(items)} items to out/items.jsonl")
from collections import Counter
print(Counter(i["domain"] for i in items))

# ---- held-out eval set: fresh arithmetic (seed 999) + unused trivia rows ----
random.seed(999)
evals = []
for i in range(20):
    op = random.choice(["+", "-", "*"])
    a, b = (random.randint(2, 20), random.randint(2, 20)) if op == "*" else (
        random.randint(2, 99), random.randint(2, 99))
    ans = eval(f"{a}{op}{b}")
    evals.append({"id": f"e_ae{i}", "domain": "arith_easy",
                  "q": f"What is {a} {op} {b}?", "answer": str(ans), "aliases": []})
for i in range(20):
    a, b = random.randint(10000, 999999), random.randint(100, 9999)
    evals.append({"id": f"e_ah{i}", "domain": "arith_hard",
                  "q": f"What is {a} * {b}?", "answer": str(a * b), "aliases": []})
for i, r in enumerate(rows[60:120]):
    evals.append({"id": f"e_tr{i}", "domain": "trivia",
                  "q": r["question"], "answer": r["answer"],
                  "aliases": [a for a in r["aliases"].split(";") if a]})
with open("out/eval_items.jsonl", "w", encoding="utf-8") as f:
    for it in evals:
        f.write(json.dumps(it) + "\n")
print(f"wrote {len(evals)} eval items to out/eval_items.jsonl")
print(Counter(i["domain"] for i in evals))
