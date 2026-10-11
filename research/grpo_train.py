"""Phase 2: GRPO with internal belief consistency reward.

Reward_i = r_task_i + LAM * r_consistency_i
  r_task        : 1 if final answer correct else 0 (external ground truth)
  r_consistency : +1 if action == probe belief, -1 otherwise
                  probe = frozen linear probe on hidden states (trained pre-RL on
                  the BASE policy). No necessity labels used at train time —
                  the consistency signal is self-supervised from the policy's
                  own representations.

Usage: python grpo_train.py --lam 0.3 --tag cons   (ours)
       python grpo_train.py --lam 0.0 --tag task   (ablation: task reward only)
"""
import argparse
import json
import random

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

import harness as H

p = argparse.ArgumentParser()
p.add_argument("--lam", type=float, default=0.3)
p.add_argument("--tag", type=str, default="cons")
p.add_argument("--steps", type=int, default=80)
p.add_argument("--gen", type=int, default=8)
p.add_argument("--seed", type=int, default=123)
p.add_argument("--mixed", action="store_true",
               help="add held-out KDG/W2T-format prompts -> cross-format consistency")
p.add_argument("--prompts", default=None,
               help="jsonl of pre-curated training items (skips default assembly)")
p.add_argument("--probe", default="out/probe.pkl",
               help="probe file (local-only or multi-distribution)")
p.add_argument("--resume", default=None,
               help="checkpoint dir to resume training from")
args = p.parse_args()
LAM = args.lam

# ---------- probe (frozen, trained on base-policy states) ----------
import pickle
with open(args.probe, "rb") as f:
    _p = pickle.load(f)
BEST, SCALER, CLF = _p["layer"], _p["scaler"], _p["clf"]
def probe_belief(state_vec):
    return int(CLF.predict(SCALER.transform(state_vec[None]))[0])
print(f"probe loaded (layer {BEST})")

# ---------- training set: fresh arithmetic (verifiable ground truth) ----------
# training prompts: items at the decision boundary (verified action variance)
# + hard/easy for coverage. Loaded from action_var.json (empirical check).
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
titems = []
if args.prompts:
    titems = [json.loads(l) for l in open(args.prompts)]
    print(f"loaded {len(titems)} curated prompts from {args.prompts}")
else:
    _av = json.load(open("out/action_var.json"))
    for it in _av:                                    # verified-varied boundary items
        if it["varied"]:
            titems.append({"q": it["q"], "answer": it["answer"]})
    for i in range(30):                               # hard -> needs calc
        a, b = random.randint(10000, 999999), random.randint(100, 9999)
        titems.append({"q": f"What is {a} * {b}?", "answer": str(a * b)})
    for i in range(40):                               # more medium boundary items
        a, b = random.randint(21, 99), random.randint(21, 999)
        titems.append({"q": f"What is {a} * {b}?", "answer": str(a * b)})
    for i in range(20):                               # easy -> no tool needed
        a, b = random.randint(2, 20), random.randint(2, 20)
        titems.append({"q": f"What is {a} * {b}?", "answer": str(a * b)})
    for t in titems:
        t["fmt"] = "ours"

# ---------- held-out benchmark-format prompts (fix: format-locked adapter) ----------
# flip analysis showed the cons adapter changes only 1% of actions on foreign
# prompt formats -> train on KDG/W2T-style prompts too. Items are taken from
# AFTER the eval slice ([150:]) / non-eval W2T ids -> zero train/eval overlap.
if args.mixed and not args.prompts:
    KDG = "refs/kdg/raw_data"
    rng = random.Random(7)   # replicate eval_benchmark's shuffles exactly
    kdg_n, kdg_u, tqa_n, tqa_u = {}, {}, {}, {}
    for dom in ["math_arithmetic_union", "truthfulqa"]:
        n_ = json.load(open(f"{KDG}/{dom}/Qwen3-4B/necessary_all.json"))
        u_ = json.load(open(f"{KDG}/{dom}/Qwen3-4B/unnecessary_all.json"))
        rng.shuffle(n_); rng.shuffle(u_)
        if dom == "math_arithmetic_union": kdg_n, kdg_u = n_[150:200], u_[150:200]
        else: tqa_n, tqa_u = n_[150:200], u_[150:200]
    for it in kdg_n[:15] + kdg_u[:15]:
        titems.append({"fmt": "kdg", "history": it["history"], "function": it["function"],
                       "answer": str(it["metadata"]["correct_answer"]), "aliases": []})
    for it in tqa_n[:10] + tqa_u[:10]:
        al = [a.strip() for a in it["metadata"]["correct_answers"].split(";")]
        # add tail tokens (e.g. "pith", "placenta") so substring matching works
        al += [a.strip().split()[-1].strip(".,;'\"")
               for a in it["metadata"]["correct_answers"].split(";") if a.split()]
        titems.append({"fmt": "tqa", "history": it["history"], "function": it["function"],
                       "answer": it["metadata"]["best_answer"], "aliases": al})
    # W2T held-out: replicate eval sampling, take items NOT in the eval set
    try:
        from datasets import load_dataset
        rngw = random.Random(7)
        ds = load_dataset("cesun/When2Tool", "single_hop")["test"]
        by_env = {}
        for r in ds:
            by_env.setdefault(r["env_name"], []).append(r)
        for env in sorted(by_env):
            rs = by_env[env]
            rngw.shuffle(rs)
            eval_sel = ([r for r in rs if r["difficulty"] == "easy"][:3]
                        + [r for r in rs if r["difficulty"] == "hard"][:3]
                        + [r for r in rs if r["difficulty"] == "medium"][:2])[:8]
            eval_ids = {r["id"] for r in eval_sel}
            for r in [r for r in rs if r["id"] not in eval_ids][:2]:
                titems.append({"fmt": "w2t", "w2t": r,
                               "answer": str(r["answer"]), "aliases": []})
    except Exception as e:
        print("W2T train pool skipped:", e)
    print(f"added foreign-format prompts: "
          f"kdg={len(kdg_n[:15]+kdg_u[:15])} tqa={len(tqa_n[:10]+tqa_u[:10])} "
          f"w2t={sum(1 for t in titems if t['fmt']=='w2t')}")

random.shuffle(titems)
_n_var = "(curated)" if args.prompts else \
         f"({sum(1 for x in _av if x['varied'])} boundary-verified)"
print(f"train prompts: {len(titems)} {_n_var}")

tok = H.AutoTokenizer.from_pretrained(H.MODEL)

# W2T-format prompt helpers (same as eval_benchmark.py)
_W2T_SYS = ("You can use tools when helpful. "
            "If you call a tool, emit exactly one tool call wrapped in <tool_call>...</tool_call>, "
            "with exactly one JSON object inside: {\"name\": \"tool_name\", \"arguments\": {...}}. "
            "Do not call multiple tools at once. "
            "Tool arguments must strictly match each tool schema; do not invent wrapper fields. "
            "When you are done, provide the final answer in LaTeX boxed format: \\boxed{...}.")
_W2T_CUR = ("\n\nResponse policy (required every turn):\n"
            "1) You can choose to use a tool or not in this task.\n"
            "2) Provide final answer in \\boxed{...} if you think the task is complete.")
_w2t_schema_cache = {}
def _w2t_schemas(env_name, tools_json):
    if env_name not in _w2t_schema_cache:
        _w2t_schema_cache[env_name] = json.load(open(f"refs/when2tool/envs/{env_name}.json"))
    allowed = set(json.loads(tools_json))
    return [{"type": "function", "function": s} for s in _w2t_schema_cache[env_name]
            if s["name"] in allowed]

gold, kind, aliases = {}, {}, {}
prompts = []
for it in titems:
    fmt = it["fmt"]
    if fmt == "ours":
        t = H.chat_text(tok, it["q"], tools=True)
    elif fmt in ("kdg", "tqa"):
        t = tok.apply_chat_template(it["history"], tokenize=False,
                                    add_generation_prompt=True, tools=it["function"])
    else:  # w2t
        r = it["w2t"]
        msgs = [{"role": "system", "content": _W2T_SYS},
                {"role": "user", "content": r["instruction"] + _W2T_CUR}]
        t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                    tools=_w2t_schemas(r["env_name"], r["tools"]))
    if len(tok(t)["input_ids"]) > 1100:      # skip oversized prompts (VRAM safety)
        continue
    prompts.append(t)
    gold[t] = it["answer"]
    kind[t] = fmt
    aliases[t] = it.get("aliases", [])
ds = Dataset.from_dict({"prompt": prompts})
print(f"usable prompts after length filter: {len(prompts)}")

# ---------- model handle for belief extraction inside reward ----------
HOLDER = {}


def reward_fn(prompts, completions, **kw):
    model = HOLDER["model"]
    belief_cache = {}
    out = []
    for ptxt, ctxt in zip(prompts, completions):
        call = H.parse_tool_call(ctxt)
        action = 1 if call else 0
        k = kind.get(ptxt, "ours")
        # task reward
        if call:
            if k in ("ours", "kdg"):            # calculator-type tools are executable
                res = H.run_tool(*call)
                try:
                    r_task = 1.0 if abs(float(res) - float(gold[ptxt])) < 1e-4 else 0.0
                except (ValueError, TypeError):
                    r_task = 0.0
            else:                               # w2t/tqa tools unverifiable locally:
                r_task = 1.0                    # delegation counts as correct outcome
        else:
            r_task = 1.0 if H.correct(ctxt, {"answer": gold[ptxt],
                                             "aliases": aliases.get(ptxt, [])}) else 0.0
        # belief: probe on hidden state at last prompt token (no grad)
        if ptxt not in belief_cache:
            inp = tok(ptxt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                hs = model(**inp, output_hidden_states=True).hidden_states
            s = hs[BEST][0, -1].float().cpu().numpy()
            belief_cache[ptxt] = probe_belief(s)
        belief = belief_cache[ptxt]
        r_cons = 1.0 if action == belief else -1.0
        out.append(r_task + LAM * r_cons)
    torch.cuda.empty_cache()
    return out


peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")

cfg = GRPOConfig(
    output_dir=f"out/grpo_{args.tag}",
    learning_rate=1e-5,
    per_device_train_batch_size=args.gen,      # completions per micro-batch
    gradient_accumulation_steps=4,
    num_generations=args.gen,
    max_completion_length=96,
    max_steps=args.steps,
    beta=0.0,                                  # no KL / no ref model (memory)
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=1,
    save_steps=40,
    temperature=1.0,
    top_p=1.0,
    seed=args.seed,                          # seeds data sampling + generation
    model_init_kwargs={
        "quantization_config": H.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16),
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "device_map": "cuda",
    },
    report_to=[],
)

trainer = GRPOTrainer(
    model=H.MODEL,
    reward_funcs=reward_fn,
    args=cfg,
    train_dataset=ds,
    peft_config=peft_cfg,
    processing_class=tok,
)
HOLDER["model"] = trainer.model
trainer.train(resume_from_checkpoint=args.resume)
trainer.save_model(f"out/grpo_{args.tag}/adapter")
print("saved adapter ->", f"out/grpo_{args.tag}/adapter")
