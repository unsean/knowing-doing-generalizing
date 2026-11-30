"""Logit lens visualization: decode every layer's hidden state through the
final norm + unembedding and show the top-k next-token predictions per layer,
like the classic nostalgebraist logit lens grid.

Usage:
  python logit_lens.py "question text" [--pos -1] [--topk 10] [--out out/logitlens.png]
  python logit_lens.py --demo     # compare a necessary vs unnecessary item
"""
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from harness import load_model, chat_text


@torch.no_grad()
def lens(model, tok, text, pos=-1, topk=10):
    """Returns (probs, tokens) per layer for one position.
    probs: [L, topk] float, tokens: [L, topk] str, plus entropy [L]."""
    inputs = tok(text, return_tensors="pt").to("cuda")
    out = model(**inputs, output_hidden_states=True)
    norm = model.model.norm
    head = model.lm_head
    L = len(out.hidden_states)
    all_probs, all_toks, ent = [], [], []
    for h in out.hidden_states:
        x = h[0, pos].unsqueeze(0)              # [1, hidden]
        logits = head(norm(x)).float()          # [1, vocab]
        p = torch.softmax(logits, dim=-1)[0]
        top = torch.topk(p, topk)
        all_probs.append(top.values.cpu().numpy())
        all_toks.append([tok.decode([i]) for i in top.indices.cpu()])
        e = -(p * torch.log(p.clamp_min(1e-12))).sum().item()
        ent.append(e)
    return np.array(all_probs), all_toks, np.array(ent), L


def render(probs, toks, ent, title, out_path, figsize=None):
    L, K = probs.shape
    if figsize is None:
        figsize = (K * 1.35 + 2, L * 0.42 + 1.5)
    fig, ax = plt.subplots(figsize=figsize, dpi=130)
    fig.patch.set_facecolor("#1a1a1a")
    ax.set_facecolor("#1a1a1a")
    ax.set_xlim(-0.5, K - 0.5)
    ax.set_ylim(L - 0.5, -0.5)
    for i in range(L):
        for j in range(K):
            p = probs[i, j]
            # purple heat: brighter = higher prob
            c = plt.cm.viridis(min(p * 3.0, 1.0))
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       facecolor=c, edgecolor="#1a1a1a", lw=0.5))
            t = toks[i][j].replace("\n", " ")
            if not all(ord(ch) < 0x2000 for ch in t):
                t = "<nonlatin>"
            elif len(t) > 11:
                t = t[:10] + "…"
            ax.text(j, i - 0.12, t, ha="center", va="center",
                    color="white", fontsize=8)
            ax.text(j, i + 0.24, f"{p:.3f}", ha="center", va="center",
                    color="#bbbbbb", fontsize=5.5)
    # row labels
    for i in range(L):
        lbl = "embed" if i == 0 else str(i)
        ax.text(-0.62, i, lbl, ha="right", va="center", color="white", fontsize=8)
    ax.text(-0.62, -1.1, "layer", ha="right", color="#aaaaaa", fontsize=9)
    ax.set_xticks(range(K))
    ax.set_xticklabels([f"#{j+1}" for j in range(K)], color="#aaaaaa", fontsize=8)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, color="white", fontsize=11, pad=14)
    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("saved:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=None)
    ap.add_argument("--pos", type=int, default=-1)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out", default="out/logitlens.png")
    args = ap.parse_args()

    model, tok = load_model()
    q = args.question or "What is 4873 + 2951?"
    text = chat_text(tok, q, tools=True)
    print("prompt chars:", len(text))
    probs, toks, ent, L = lens(model, tok, text, pos=args.pos, topk=args.topk)
    n_layers = L - 1
    # where does <tool_call> first appear in top-k?
    first_tool = None
    for i in range(L):
        if any("<tool_call>" in t or t.strip() == "{" for t in toks[i]):
            first_tool = i
            break
    print(f"layers: {n_layers} (+embedding); first tool-ish token in top-{args.topk}: layer {first_tool}")
    render(probs, toks, ent, f"Logit lens — last prompt token — {q[:60]}", args.out)


if __name__ == "__main__":
    main()
