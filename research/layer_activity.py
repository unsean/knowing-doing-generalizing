"""Per-layer activity profile for a single query — Welch-Labs-style.

For each layer, measure how much the layer rewrites the residual stream at
the last (decision) position, split into attention vs MLP contributions.
Layers with large contributions are the ones 'doing the work' for this query.

Outputs one PNG with:
  A. ||delta h|| per layer (attention vs MLP stacked), at the decision position
  B. same, averaged over ALL positions (context-wide activity)
  C. top-1 logit-lens token per layer (what the stream 'says' at that depth)

Usage: python layer_activity.py "Compute 4873 * 2951"
"""
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from harness import load_model, chat_text


@torch.no_grad()
def profile(model, tok, text):
    inputs = tok(text, return_tensors="pt").to("cuda")
    n = inputs["input_ids"].shape[1]

    attn_outs, mlp_outs = {}, {}

    def mk_hook(store, key):
        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            store[key] = o.detach().float().cpu()
        return hook

    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_hook(mk_hook(attn_outs, i)))
        hooks.append(layer.mlp.register_forward_hook(mk_hook(mlp_outs, i)))

    out = model(**inputs, output_hidden_states=True)
    for h in hooks:
        h.remove()

    # attention module output is post-o_proj per-position contribution [1, n, hidden]
    # (qwen3 self_attn returns (attn_output, attn_weights) or just tensor depending on version)
    L = len(model.model.layers)
    norm, head = model.model.norm, model.lm_head
    tc_id = tok.convert_tokens_to_ids("<tool_call>")

    a_last, m_last, a_all, m_all = [], [], [], []
    top_tok = []
    for i in range(L):
        a = attn_outs[i][0]   # [n, hidden]
        m = mlp_outs[i][0]
        a_last.append(a[-1].norm().item())
        m_last.append(m[-1].norm().item())
        a_all.append(a.norm(dim=-1).mean().item())
        m_all.append(m.norm(dim=-1).mean().item())

    # top-1 lens token per layer at decision position
    for h in out.hidden_states[1:]:  # skip embedding row
        x = h[0, -1].unsqueeze(0)
        logits = head(norm(x)).float()[0]
        tid = logits.argmax().item()
        top_tok.append(tok.decode([tid]).replace("\n", " ")[:14])
    return np.array(a_last), np.array(m_last), np.array(a_all), np.array(m_all), top_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="Compute 4873 * 2951")
    ap.add_argument("--out", default="out/layer_activity.png")
    args = ap.parse_args()

    model, tok = load_model()
    text = chat_text(tok, args.question, tools=True)
    a_last, m_last, a_all, m_all, top_tok = profile(model, tok, text)
    L = len(a_last)
    x = np.arange(L)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 8), dpi=130, sharex=True)
    fig.patch.set_facecolor("#1a1a1a")

    for ax, (aa, mm), title in [
        (axes[0], (a_last, m_last), "A. Layer contribution at the DECISION position (last token)"),
        (axes[1], (a_all, m_all), "B. Layer contribution averaged over ALL positions"),
    ]:
        ax.set_facecolor("#1a1a1a")
        ax.bar(x, aa, color="#4a9eff", label="attention")
        ax.bar(x, mm, bottom=aa, color="#ff9f40", label="mlp")
        ax.set_ylabel("output norm", color="white")
        ax.set_title(title, color="white", fontsize=11)
        ax.tick_params(colors="white")
        ax.legend(facecolor="#222", labelcolor="white", framealpha=0.8)
        ax.grid(alpha=0.2, color="#888")
        for s in ax.spines.values():
            s.set_color("#555")

    axes[1].set_xlabel("layer", color="white")
    # annotate top-1 lens token every few layers
    for i in range(0, L, 2):
        axes[0].annotate(top_tok[i], (i, a_last[i] + m_last[i]),
                         rotation=75, fontsize=6, color="#bbb",
                         xytext=(0, 4), textcoords="offset points")

    plt.tight_layout()
    plt.savefig(args.out, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("saved:", args.out)

    print("\nper-layer total contribution at decision position:")
    tot = a_last + m_last
    order = np.argsort(-tot)
    print("most active layers:", order[:8].tolist())
    print("least active layers:", order[-8:].tolist())
    for i in range(L):
        print(f"  layer {i:2d}: attn {a_last[i]:6.1f}  mlp {m_last[i]:6.1f}  top-token {top_tok[i]!r}")


if __name__ == "__main__":
    main()
