"""Decision anatomy heatmap — how the tool-call decision gets made.

Two layer x position heatmaps per query:
  A. projection of each position's hidden state onto the necessity direction
     (per-layer probes trained on pooled states) — where the BELIEF lives
  B. logit-lens logP(<tool_call>) per layer per position — where the ACTION
     pressure lives

Run for an arith item (calls) and optionally a tqa item for contrast.

Usage: python decision_heatmap.py
"""
import json
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"


def train_layer_probes():
    S_loc = np.load("out/states.npz")["states"]
    y_loc = np.array([json.loads(l)["necessity"] for l in open("out/actions.jsonl")])
    S_ext = np.load("out/probe_extra_states.npz")["states"]
    rec = [json.loads(l) for l in open("out/probe_extra_records.jsonl")]
    y_ext = np.array([r["necessity"] for r in rec])
    S = np.concatenate([S_loc, S_ext], axis=0)
    y = np.concatenate([y_loc, y_ext])
    L = S.shape[1]
    dirs = []
    for l in range(L):
        sc = StandardScaler().fit(S[:, l, :])
        clf = LogisticRegression(max_iter=1500).fit(sc.transform(S[:, l, :]), y)
        w = (clf.coef_[0] / sc.scale_).astype(np.float32)
        nw = np.linalg.norm(w)
        dirs.append(w / nw if nw > 0 else np.zeros_like(w))
    return np.array(dirs)  # [L, H]


@torch.no_grad()
def capture_full(model, tok, text):
    inputs = tok(text, return_tensors="pt").to("cuda")
    out = model(**inputs, output_hidden_states=True)
    # [L, seq, H]
    hs = torch.stack([h[0].float().cpu() for h in out.hidden_states])
    ids = inputs["input_ids"][0].cpu()
    return hs, ids


@torch.no_grad()
def lens_logp(model, tok, hs, tc_id):
    norm, head = model.model.norm, model.lm_head
    L, n, Hdim = hs.shape
    out = np.zeros((L, n))
    for l in range(L):
        x = hs[l].cuda().to(torch.bfloat16)
        logits = head(norm(x)).float()
        lp = torch.log_softmax(logits, dim=-1)[:, tc_id]
        out[l] = lp.cpu().numpy()
    return out


def main():
    print("training per-layer probes (cpu, few min)...", flush=True)
    dirs = train_layer_probes()

    model, tok = H.load_model()
    H.tok_global = tok
    tc_id = tok.convert_tokens_to_ids("<tool_call>")

    # pick one arith item (same as single-query viz)
    nec = json.load(open(f"{KDG}/math_arithmetic_union/Qwen3-4B/necessary_all.json"))
    random.shuffle(nec)
    text = None
    for it in nec[:150]:
        t = tok.apply_chat_template(it["history"], tokenize=False,
                                    add_generation_prompt=True, tools=it["function"])
        if len(tok(t)["input_ids"]) <= 1200:
            text = t
            question = ""
            for m in reversed(it["history"]):
                if m.get("role") == "user":
                    question = m["content"][:60]
                    break
            break

    hs, ids = capture_full(model, tok, text)
    L, n, Hdim = hs.shape
    print(f"captured [L={L}, seq={n}, H={Hdim}]")

    # necessity projection per layer per position (each layer with its own probe dir)
    proj = np.zeros((L, n))
    for l in range(L):
        proj[l] = hs[l].numpy() @ dirs[l]
    # center per layer for readability
    proj_c = proj - proj.mean(axis=1, keepdims=True)

    tc_lp = lens_logp(model, tok, hs, tc_id)

    # token labels, compressed
    toks = [tok.decode([i]).replace("\n", " ")[:8] for i in ids]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), dpi=130)
    fig.patch.set_facecolor("#1a1a1a")

    im0 = axes[0].imshow(proj_c, aspect="auto", cmap="RdBu_r",
                         vmin=-np.abs(proj_c).max() * 0.7,
                         vmax=np.abs(proj_c).max() * 0.7)
    axes[0].set_title("A. necessity-direction activation per layer x position "
                      "(red = pushes NEEDED)", color="white", fontsize=10)
    fig.colorbar(im0, ax=axes[0], fraction=0.02)

    im1 = axes[1].imshow(tc_lp, aspect="auto", cmap="viridis",
                         vmin=-20, vmax=0)
    axes[1].set_title("B. logit-lens logP(<tool_call>) per layer x position "
                      "(bright = action pressure)", color="white", fontsize=10)
    fig.colorbar(im1, ax=axes[1], fraction=0.02)

    for ax in axes:
        ax.set_facecolor("#1a1a1a")
        ax.set_ylabel("layer", color="white")
        ax.tick_params(colors="white", labelsize=7)
        step = max(n // 30, 1)
        ax.set_xticks(np.arange(0, n, step))
        ax.set_xticklabels([toks[i] for i in range(0, n, step)],
                           rotation=80, fontsize=5.5, color="#aaa")
        for s in ax.spines.values():
            s.set_color("#555")
    axes[1].set_xlabel("token position", color="white")

    fig.suptitle(f"decision anatomy — {question}", color="white", fontsize=11)
    plt.tight_layout()
    plt.savefig("out/decision_heatmap.png", facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    print("saved -> out/decision_heatmap.png")

    np.savez_compressed("out/decision_heatmap_data.npz",
                        proj=proj, tc_lp=tc_lp,
                        toks=np.array(toks), ids=ids.numpy())


if __name__ == "__main__":
    main()
