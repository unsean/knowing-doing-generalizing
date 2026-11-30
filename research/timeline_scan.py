"""Phase 1 — decision-formation timeline across many items.

For each item, compute the per-layer logit gap logP(<tool_call>) - logP(best alt)
at the last prompt position. The final-layer gap sign is exactly the greedy
decision. Measure where the decision forms (first sustained crossing) and how
the curves differ between arith (saturated prior) and TQA.

Output: out/timeline_scan.json + out/timeline_scan.png
"""
import json
import random
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import harness as H

random.seed(7)
KDG = "refs/kdg/raw_data"


def load_items(domain, path, cap=40, maxtok=1200):
    nec = json.load(open(f"{KDG}/{path}/Qwen3-4B/necessary_all.json"))
    random.shuffle(nec)
    out = []
    for it in nec[:300]:
        msgs = it["history"]
        text = H.tok_global.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=True,
                                                tools=it["function"])
        if len(H.tok_global(text)["input_ids"]) <= maxtok:
            out.append(text)
        if len(out) >= cap:
            break
    print(f"{domain}: {len(out)} items")
    return out


@torch.no_grad()
def gap_curve(model, tok, text, tc_id):
    inputs = tok(text, return_tensors="pt").to("cuda")
    out = model(**inputs, output_hidden_states=True)
    norm, head = model.model.norm, model.lm_head
    gaps = []
    for h in out.hidden_states:
        x = h[0, -1].unsqueeze(0)
        logits = head(norm(x)).float()[0]
        lp = torch.log_softmax(logits, dim=-1)
        tc = lp[tc_id].item()
        masked = lp.clone()
        masked[tc_id] = -1e9
        gaps.append(tc - masked.max().item())
    return np.array(gaps)


def formation_layer(gaps, thresh=0.0, sustain=3):
    """First layer where gap > thresh and stays positive for `sustain` layers."""
    L = len(gaps)
    for l in range(L - sustain):
        if all(gaps[l + k] > thresh for k in range(sustain)):
            return l
    return None


def main():
    model, tok = H.load_model()
    H.tok_global = tok
    tc_id = tok.convert_tokens_to_ids("<tool_call>")

    arith = load_items("arith", "math_arithmetic_union")
    tqa = load_items("tqa", "truthfulqa")

    recs = []
    for domain, items in [("arith", arith), ("tqa", tqa)]:
        for k, text in enumerate(items):
            g = gap_curve(model, tok, text, tc_id)
            recs.append({
                "domain": domain,
                "gaps": g.tolist(),
                "final_gap": float(g[-1]),
                "calls": bool(g[-1] > 0),
                "formation": formation_layer(g),
            })
            if (k + 1) % 10 == 0:
                print(f"  {domain} {k+1}/{len(items)}", flush=True)

    json.dump(recs, open("out/timeline_scan.json", "w"))
    print("json -> out/timeline_scan.json")

    # ---- analysis ----
    L = len(recs[0]["gaps"])
    x = np.arange(L)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=130)
    fig.patch.set_facecolor("#1a1a1a")

    ax = axes[0]
    ax.set_facecolor("#1a1a1a")
    for domain, color in [("arith", "#ff5a5a"), ("tqa", "#4a9eff")]:
        sub = [r for r in recs if r["domain"] == domain]
        M = np.array([r["gaps"] for r in sub])
        ax.plot(x, M.mean(0), color=color, lw=2,
                label=f"{domain} mean (n={len(sub)})")
        ax.fill_between(x, M.mean(0) - M.std(0) / np.sqrt(len(sub)),
                        M.mean(0) + M.std(0) / np.sqrt(len(sub)),
                        color=color, alpha=0.2)
    ax.axhline(0, color="#777", ls="--", lw=1)
    ax.set_title("logit gap per layer — mean ± se", color="white")
    ax.set_xlabel("layer", color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#222", labelcolor="white")
    ax.grid(alpha=0.2, color="#888")
    for s in ax.spines.values():
        s.set_color("#555")

    ax = axes[1]
    ax.set_facecolor("#1a1a1a")
    for i, (domain, color) in enumerate([("arith", "#ff5a5a"), ("tqa", "#4a9eff")]):
        fl = [r["formation"] for r in recs
              if r["domain"] == domain and r["formation"] is not None]
        if fl:
            ax.hist(fl, bins=np.arange(0, L + 2) - 0.5, alpha=0.65, color=color,
                    label=f"{domain} (n={len(fl)})")
    ax.set_title("distribution of decision-formation layer", color="white")
    ax.set_xlabel("first layer where gap stays positive", color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#222", labelcolor="white")
    ax.grid(alpha=0.2, color="#888")
    for s in ax.spines.values():
        s.set_color("#555")

    plt.tight_layout()
    plt.savefig("out/timeline_scan.png", facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    print("png -> out/timeline_scan.png")

    # stats
    for domain in ["arith", "tqa"]:
        sub = [r for r in recs if r["domain"] == domain]
        calls = np.mean([r["calls"] for r in sub])
        fl = [r["formation"] for r in sub if r["formation"] is not None]
        print(f"{domain}: call-rate(by final gap) {calls:.2f}, "
              f"formation mean {np.mean(fl) if fl else float('nan'):.1f} "
              f"median {np.median(fl) if fl else float('nan'):.0f} n={len(fl)}")


if __name__ == "__main__":
    main()
