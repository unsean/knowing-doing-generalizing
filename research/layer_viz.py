"""Layer-wise visualization of the tool-call decision.

Panel A: probe AUROC per layer (from phase1_result.json) — where necessity is decodable.
Panel B: logit gap (logP <tool_call> - logP best alternative) per layer at the last
         prompt token — where the action decision crystallizes.
Panel C: token occlusion heatmap (from attrib JSON) — which prompt tokens drive it.

Usage: python layer_viz.py "Compute 4873 * 2951"
"""
import argparse
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from harness import load_model, chat_text


@torch.no_grad()
def layer_gap_curve(model, tok, text, tc_id):
    """Per layer: log-prob of <tool_call> minus best non-tool alternative,
    decoded through final norm + lm_head at the last position."""
    inputs = tok(text, return_tensors="pt").to("cuda")
    out = model(**inputs, output_hidden_states=True)
    norm, head = model.model.norm, model.lm_head
    gaps, tc_lps, alts = [], [], []
    for h in out.hidden_states:
        x = h[0, -1].unsqueeze(0)
        logits = head(norm(x)).float()[0]
        lp = torch.log_softmax(logits, dim=-1)
        tc = lp[tc_id].item()
        # best alternative: exclude special tokens for a cleaner comparison
        masked = lp.clone()
        masked[tc_id] = -1e9
        alt = masked.max().item()
        gaps.append(tc - alt)
        tc_lps.append(tc)
        alts.append(alt)
    return np.array(gaps), np.array(tc_lps)


def render_token_heatmap_png(rec, out_png, width=100):
    """Render occlusion attributions as wrapped colored token rows."""
    toks, attr = rec["tokens"], np.array(rec["attr"])
    mx = np.abs(attr).max() or 1.0
    # group tokens into rows by character width
    rows, cur, curw = [], [], 0
    for t, a in zip(toks, attr):
        w = max(len(t), 1)
        if curw + w > width:
            rows.append(cur)
            cur, curw = [], 0
        cur.append((t, a))
        curw += w
    if cur:
        rows.append(cur)
    nrows = len(rows)
    fig, ax = plt.subplots(figsize=(width * 0.115 + 1, nrows * 0.42 + 0.8), dpi=130)
    fig.patch.set_facecolor("#1a1a1a")
    ax.set_facecolor("#1a1a1a")
    ax.axis("off")
    y = 0
    for row in rows:
        x = 0
        for t, a in row:
            v = a / mx
            color = (1, 0.25, 0.25, abs(v) * 0.9) if v >= 0 else (0.3, 0.5, 1, abs(v) * 0.9)
            disp = t.replace("\n", "\\n")
            ax.text(x, -y, disp, color="white", fontsize=8, family="monospace",
                    va="center", ha="left",
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=color,
                              edgecolor="none"))
            x += max(len(disp), 1) + 0.6
        y += 1
    ax.set_ylim(-nrows - 0.5, 1.2)
    ax.set_xlim(-1, width + 8)
    ax.set_title("red = pushes CALL, blue = pushes NO-CALL, brighter = stronger",
                 color="#ccc", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("token heatmap ->", out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="Compute 4873 * 2951")
    ap.add_argument("--out", default="out/layer_viz.png")
    args = ap.parse_args()

    phase = json.load(open("out/phase1_result.json"))
    auroc = np.array(phase["auroc_per_layer"])

    model, tok = load_model()
    tc_id = tok.convert_tokens_to_ids("<tool_call>")
    text = chat_text(tok, args.question, tools=True)
    gaps, tc_lps = layer_gap_curve(model, tok, text, tc_id)
    print("decision gap per layer (logP tool_call - best alt):")
    print(np.round(gaps, 2).tolist())

    L = len(auroc)
    x = np.arange(L)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), dpi=130, sharex=True)
    fig.patch.set_facecolor("#1a1a1a")

    ax = axes[0]
    ax.set_facecolor("#1a1a1a")
    ax.plot(x, auroc, color="#ffb340", lw=2, marker="o", ms=3)
    ax.axhline(0.5, color="#555", ls="--", lw=1)
    ax.set_ylabel("probe AUROC", color="white")
    ax.set_title("A. Where necessity is decodable (probe per layer)",
                 color="white", fontsize=11)
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#555")
    ax.grid(alpha=0.2, color="#888")

    ax = axes[1]
    ax.set_facecolor("#1a1a1a")
    ax.plot(x, gaps, color="#ff5a5a", lw=2, marker="o", ms=3)
    ax.axhline(0, color="#555", ls="--", lw=1)
    ax.set_xlabel("layer", color="white")
    ax.set_ylabel("logit gap", color="white")
    ax.set_title(f"B. Where the CALL decision forms — logP(<tool_call>) − logP(best alt)  [{args.question}]",
                 color="white", fontsize=11)
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#555")
    ax.grid(alpha=0.2, color="#888")

    plt.tight_layout()
    plt.savefig(args.out, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("layer viz ->", args.out)

    # token heatmap png from existing attribution json
    try:
        rec = json.load(open("out/attrib_arith.json"))
        render_token_heatmap_png(rec, "out/attrib_arith.png")
    except FileNotFoundError:
        print("no attrib json yet, skipping token heatmap")


if __name__ == "__main__":
    main()
