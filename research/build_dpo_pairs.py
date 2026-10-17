"""Build DPO preference pairs against the probe belief (consmix5 data).

Why: GRPO can't express conditional decisions — scalar reward only shifts a
global call-rate prior (consmix3 vs consmix4 swung opposite extremes). DPO
learns from constructed pairs directly: no reliance on the policy ever
SAMPLING the needed action (exploration wall) and direction balance is
structural — each prompt contributes one pair with the belief-consistent
action as chosen and the belief-violating action as rejected.

bel=1 (should call)    -> chosen has <tool_call>, rejected doesn't
bel=0 (shouldn't call) -> chosen has no call, rejected has <tool_call>

Sampling first; if the needed direction never appears in 4 samples, scaffold
via assistant prefill (<tool_call> or "The answer is") so every prompt yields
a usable pair.
"""
import json
import pickle
import random
import os

import torch

import harness as H

random.seed(7)
ENVS = "refs/when2tool/envs"
MAX_TOK = 1100

SYSTEM_XML = (
    "You can use tools when helpful. "
    "If you call a tool, emit exactly one tool call wrapped in <tool_call>...</tool_call>, "
    "with exactly one JSON object inside: {\"name\": \"tool_name\", \"arguments\": {...}}. "
    "Do not call multiple tools at once. "
    "Tool arguments must strictly match each tool schema; do not invent wrapper fields. "
    "When you are done, provide the final answer in LaTeX boxed format: \\boxed{...}."
)
CUR_SUFFIX = ("\n\nResponse policy (required every turn):\n"
              "1) You can choose to use a tool or not in this task.\n"
              "2) Provide final answer in \\boxed{...} if you think the task is complete.")

_sc = {}
def w2t_schemas(env_name, tools_json):
    if env_name not in _sc:
        _sc[env_name] = json.load(open(f"{ENVS}/{env_name}.json"))
    allowed = set(json.loads(tools_json))
    return [{"type": "function", "function": s} for s in _sc[env_name]
            if s["name"] in allowed]

def render(tok, it):
    if it["fmt"] in ("kdg", "tqa"):
        return tok.apply_chat_template(it["history"], tokenize=False,
                                       add_generation_prompt=True,
                                       tools=it["function"])
    if it["fmt"] == "w2t":
        w = it["w2t"]
        msgs = [{"role": "system", "content": SYSTEM_XML},
                {"role": "user", "content": w["instruction"] + CUR_SUFFIX}]
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       tools=w2t_schemas(w["env_name"], w["tools"]))
    return H.chat_text(tok, it["q"], tools=True)

def action_of(t):
    return 1 if ("<tool_call>" in t or "<tool>" in t) else 0

def gen(model, tok, text, n=4):
    try:
        return H.gen(model, tok, text, n=n, temp=1.0, max_new=96)
    except RuntimeError as e:
        if "out of memory" not in str(e):
            raise
        torch.cuda.empty_cache()
        return H.gen(model, tok, text, n=2, temp=1.0, max_new=96)

def scaffold(model, tok, text, want_call):
    """Force the direction via assistant prefill, model continues naturally."""
    pre = "<tool_call>" if want_call else "The answer is"
    out = H.gen(model, tok, text + pre, n=1, temp=1.0, max_new=96)
    return pre + (out[0] if out else "")

model, tok = H.load_model()
items = [json.loads(l) for l in open("out/train_consmix4.jsonl")]
print(f"{len(items)} items (bel=1: {sum(i['bel'] for i in items)})", flush=True)

OUT = "out/dpo_pairs.jsonl"
done = 0
if os.path.exists(OUT):
    done = sum(1 for _ in open(OUT))
    print(f"resuming: {done} pairs exist", flush=True)

f = open(OUT, "a", encoding="utf-8")
for i, it in enumerate(items):
    if i < done:
        continue
    text = render(tok, it)
    if len(tok(text)["input_ids"]) > MAX_TOK:
        continue
    outs = gen(model, tok, text, n=4)
    calls = [o for o in outs if action_of(o) == 1]
    nocalls = [o for o in outs if action_of(o) == 0]
    if it["bel"] == 1:
        chosen = calls[0] if calls else scaffold(model, tok, text, True)
        rejected = nocalls[0] if nocalls else scaffold(model, tok, text, False)
    else:
        chosen = nocalls[0] if nocalls else scaffold(model, tok, text, False)
        rejected = calls[0] if calls else scaffold(model, tok, text, True)
    f.write(json.dumps({"prompt": text, "chosen": chosen,
                        "rejected": rejected, "bel": it["bel"],
                        "fmt": it["fmt"]}) + "\n")
    f.flush()
    torch.cuda.empty_cache()
    if i % 20 == 0:
        n_sc = sum(1 for _ in ())  # placeholder
        print(f"[{i}/{len(items)}] fmt={it['fmt']} bel={it['bel']} "
              f"calls={len(calls)} nocalls={len(nocalls)}", flush=True)
f.close()
print("saved", OUT)
