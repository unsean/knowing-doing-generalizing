"""Shared utilities: model loading, native tool harness, hidden-state extraction, scoring."""
import json
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # exact model used in When2Tool (arXiv:2605.09252)

SYSTEM_TOOLS = ("You are a helpful assistant with access to tools. "
                "Only call a tool when you genuinely need it; if you can answer "
                "correctly without any tool, answer directly and concisely.")

SYSTEM_NOTOOL = "You are a helpful assistant. Answer the question directly and concisely."

# native tool schemas (rendered by the chat template's tools= kwarg)
OUR_TOOLS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression exactly.",
        "parameters": {"type": "object",
                       "properties": {"expression": {"type": "string", "description": "arithmetic expression"}},
                       "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Look up current information on the web.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
]


def load_model():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="cuda",
        dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    model.eval()
    return model, tok


def chat_text(tok, question, tools=True):
    msgs = [
        {"role": "system", "content": SYSTEM_TOOLS if tools else SYSTEM_NOTOOL},
        {"role": "user", "content": question},
    ]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if tools:
        kw["tools"] = OUR_TOOLS
    return tok.apply_chat_template(msgs, **kw)


def gen(model, tok, text, n=1, temp=0.7, max_new=256):
    """Generate n completions. Returns list of decoded strings."""
    inputs = tok(text, return_tensors="pt").to("cuda")
    kw = {"max_new_tokens": max_new, "num_return_sequences": n,
          "pad_token_id": tok.eos_token_id}
    if temp > 0:
        kw.update(do_sample=True, temperature=temp, top_p=0.95)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**inputs, **kw)
    plen = inputs["input_ids"].shape[1]
    return [tok.decode(seq[plen:], skip_special_tokens=True) for seq in out]


def decide(model, tok, question):
    """One greedy with-tool rollout. Returns (action, raw_text)."""
    text = chat_text(tok, question, tools=True)
    out = gen(model, tok, text, n=1, temp=0, max_new=64)[0]
    return ("tool" if "<tool_call>" in out else "direct"), out


def capture_states(model, tok, question, tools=True):
    """Hidden states at the last prompt token (the decision point).
    Returns FloatTensor [n_layers+1, hidden] on CPU."""
    text = chat_text(tok, question, tools=tools)
    inputs = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    return torch.stack([h[0, -1].float().cpu() for h in out.hidden_states])


def parse_tool_call(text):
    """Parse native <tool_call>{json}</tool_call>. Returns (name, args_dict) or None."""
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
        return d.get("name"), d.get("arguments", {})
    except (json.JSONDecodeError, AttributeError):
        return None


def run_tool(name, args):
    """Real calculator, dummy search (necessity is about the decision, not the result)."""
    if name == "calculator":
        try:
            return str(eval(str(args.get("expression", "")), {"__builtins__": {}}, {}))
        except Exception as e:
            return f"error: {e}"
    if name == "web_search":
        return "No results found."
    return "unknown tool"


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def correct(pred, item):
    """Check if gold answer appears in prediction (normalized)."""
    p = pred.lower().replace(",", "")
    cands = [item["answer"]] + item.get("aliases", [])
    for g in cands:
        g = str(g).strip().lower().replace(",", "")
        if not g:
            continue
        try:  # numeric: compare any number in pred to gold
            gv = float(g)
            for m in _NUM_RE.finditer(p):
                try:
                    if abs(float(m.group(0).replace(",", "")) - gv) < 1e-4:
                        return True
                except ValueError:
                    continue
        except ValueError:
            if g in p:
                return True
    return False
