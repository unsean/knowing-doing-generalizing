"""Residual stream visualization — Welch Labs style.

The hidden state at the decision position is a 2560-dim vector (Qwen3-4B).
Reshape to 64x40 and render as pixel intensities, per layer, on a SHARED
color scale so the growth of outlier activations is visible.

Outputs:
  out/residual_grid.png  — panel of selected layers
  out/residual_anim.gif  — animated walk through all layers

Usage: python residual_viz.py "Compute 4873 * 2951"
"""
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import io
from harness import load_model, chat_text

ROWS, COLS = 40, 64  # 40*64 = 2560


@torch.no_grad()
def grab(model, tok, text):
    inputs = tok(text, return_tensors="pt").to("cuda")
    out = model(**inputs, output_hidden_states=True)
    return torch.stack([h[0, -1].float().cpu() for h in out.hidden_states])  # [37, 2560]


def panel(states, picks, vmax, title, out_png):
    n = len(picks)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.1), dpi=130)
    fig.patch.set_facecolor("#1a1a1a")
    axes = np.array(axes).reshape(-1)
    for k, ax in enumerate(axes):
        ax.set_xticks([])
        ax.set_yticks([])
        if k >= n:
            ax.axis("off")
            continue
        l = picks[k]
        v = states[l].numpy().reshape(ROWS, COLS)
        ax.imshow(v, cmap="viridis", vmin=-vmax, vmax=vmax, aspect="auto")
        lbl = "embed" if l == 0 else f"layer {l}"
        ax.set_title(lbl, color="white", fontsize=9)
    fig.suptitle(title, color="white", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_png, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("grid ->", out_png)


def anim(states, vmax, title, out_gif):
    frames = []
    L = states.shape[0]
    for l in range(L):
        fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=90)
        fig.patch.set_facecolor("#1a1a1a")
        v = states[l].numpy().reshape(ROWS, COLS)
        ax.imshow(v, cmap="viridis", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        lbl = "embedding" if l == 0 else f"layer {l} / {L - 1}"
        ax.set_title(f"{title} — {lbl}", color="white", fontsize=10)
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png", facecolor=fig.get_facecolor(),
                    bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).copy())
    frames[0].save(out_gif, save_all=True, append_images=frames[1:],
                   duration=450, loop=0)
    print("gif ->", out_gif)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="Compute 4873 * 2951")
    args = ap.parse_args()

    model, tok = load_model()
    text = chat_text(tok, args.question, tools=True)
    states = grab(model, tok, text)
    print("states:", states.shape)

    # shared scale: 98th percentile of |values| so structure is visible
    vmax = float(np.quantile(np.abs(states.numpy()), 0.98))
    print(f"shared scale vmax = {vmax:.1f}")

    # outlier dims: which dimensions spike hardest in late layers?
    late = states[30:].abs().max(dim=0).values
    top_dims = late.argsort(descending=True)[:10]
    print("hardest-spiking dimensions in late layers:", top_dims.tolist())
    print("their peak values:", [round(float(late[d]), 1) for d in top_dims])

    picks = [0, 1, 4, 8, 12, 16, 20, 21, 24, 28, 30, 32, 33, 34, 35, 36]
    title = f"residual stream at decision position — {args.question}"
    panel(states, picks, vmax, title, "out/residual_grid.png")
    anim(states, vmax, args.question, "out/residual_anim.gif")


if __name__ == "__main__":
    main()
