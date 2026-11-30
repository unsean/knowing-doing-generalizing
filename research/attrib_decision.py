"""Token-level occlusion attribution for the tool-call decision.

For each prompt token position i: replace token i with a neutral filler,
re-run the forward pass, and measure how much P(<tool_call>) at the last
prompt position drops. Positive attribution = removing the token makes the
model less likely to call the tool (the token pushes toward calling).

Outputs an HTML heatmap (tokens colored by attribution) plus a JSON record.

Usage:
  python attrib_decision.py "Compute 4873 * 2951"
"""
import argparse
import html
import json
import torch
import numpy as np
from harness import load_model, chat_text

FILLER = " "  # neutral replacement token


@torch.no_grad()
def toolcall_logprob(model, inputs, tc_id):
    out = model(**inputs)
    logits = out.logits[0, -1].float()
    return torch.log_softmax(logits, dim=-1)[tc_id].item()


@torch.no_grad()
def batch_toolcall_logprob(model, batch_ids, attn, tc_id):
    out = model(input_ids=batch_ids, attention_mask=attn)
    logits = out.logits[:, -1].float()
    lp = torch.log_softmax(logits, dim=-1)[:, tc_id]
    return lp.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="Compute 4873 * 2951")
    ap.add_argument("--out-html", default="out/attrib.html")
    ap.add_argument("--out-json", default="out/attrib.json")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    model, tok = load_model()
    text = chat_text(tok, args.question, tools=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    ids = inputs["input_ids"][0]
    n = ids.shape[0]
    print("prompt tokens:", n)

    tc_id = tok.convert_tokens_to_ids("<tool_call>")
    filler_id = tok.encode(FILLER, add_special_tokens=False)[0]
    print("tool_call id:", tc_id, "| filler id:", filler_id)

    base = toolcall_logprob(model, inputs, tc_id)
    print(f"baseline log P(<tool_call>): {base:.3f}")

    # occlude each position in batches
    occluded = np.zeros(n, dtype=np.float32)
    order = list(range(n))
    for s in range(0, n, args.batch):
        chunk = order[s:s + args.batch]
        mats, masks = [], []
        for i in chunk:
            mod = ids.clone()
            mod[i] = filler_id
            mats.append(mod)
            masks.append(torch.ones_like(mod))
        batch_ids = torch.stack(mats).to("cuda")
        attn = torch.stack(masks).to("cuda")
        lps = batch_toolcall_logprob(model, batch_ids, attn, tc_id)
        for k, i in enumerate(chunk):
            occluded[i] = lps[k]
        print(f"  {min(s + args.batch, n)}/{n} positions done")

    attr = base - occluded  # positive = token pushes toward tool call
    toks = [tok.decode([t]) for t in ids.cpu()]

    # section boundaries via chat template markers
    joined = "".join(toks)
    q_start = joined.rfind(args.question[:20]) if args.question[:20] in joined else -1

    rec = {
        "question": args.question,
        "base_logp": base,
        "tokens": toks,
        "attr": attr.tolist(),
    }
    json.dump(rec, open(args.out_json, "w"))
    print("json ->", args.out_json)

    # top influential tokens
    idx = np.argsort(-np.abs(attr))[:25]
    print("\ntop-25 influential positions (positive=pushes toward call):")
    for i in idx:
        t = toks[i].replace("\n", "\\n")
        print(f"  pos {i:4d}  attr {attr[i]:+.3f}  token {t!r}")

    # HTML heatmap
    mx = np.abs(attr).max() or 1.0
    parts = [
        "<html><body style='background:#1a1a1a;color:#eee;font-family:monospace;"
        "font-size:15px;line-height:2;padding:24px'>",
        f"<h3>Attribution for &lt;tool_call&gt; decision — {html.escape(args.question)}</h3>",
        "<p>red = pushes toward CALL &nbsp;|&nbsp; blue = pushes toward NO-CALL"
        " &nbsp;|&nbsp; brighter = stronger. baseline logP "
        f"{base:.3f}</p><div>",
    ]
    for t, a in zip(toks, attr):
        v = a / mx
        if v >= 0:
            color = f"rgba(255,60,60,{abs(v) * 0.85:.2f})"
        else:
            color = f"rgba(70,130,255,{abs(v) * 0.85:.2f})"
        disp = html.escape(t).replace("\n", "<br>").replace(" ", "&nbsp;")
        parts.append(
            f"<span style='background:{color};padding:2px 1px;border-radius:2px' "
            f"title='attr {a:+.3f}'>{disp}</span>"
        )
    parts.append("</div></body></html>")
    open(args.out_html, "w", encoding="utf-8").write("".join(parts))
    print("html ->", args.out_html)


if __name__ == "__main__":
    main()
