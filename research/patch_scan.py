"""Phase 2 — causal layer-necessity scan via layer bypass ablation.

For each layer L: at the decision position only, replace the layer's output
with its input (the layer never happened at that position). Measure the drop
in logP(<tool_call>) at the final layer. Large drop = the layer is causally
necessary for the call decision.

Runs on a sample of arith items (saturated calls). Output:
out/patch_scan.json + out/patch_scan.png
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


def load_arith(cap=8):
    nec = json.load(open(f"{KDG}/math_arithmetic_union/Qwen3-4B/necessary_all.json"))
    random.shuffle(nec)
    out = []
    for it in nec[:150]:
        text = H.tok_global.apply_chat_template(it["history"], tokenize=False,
                                                add_generation_prompt=True,
                                                tools=it["function"])
        if len(H.tok_global(text)["input_ids"]) <= 1200:
            out.append(text)
        if len(out) >= cap:
            break
    return out


@torch.no_grad()
def final_tc_logp(model, tok, text, tc_id, bypass_layer=None):
    inputs = tok(text, return_tensors="pt").to("cuda")
    hook = None
    if bypass_layer is not None:
        layer = model.model.layers[bypass_layer]

        def mk(mod, args, output):
            hin = args[0]
            if isinstance(output, tuple):
                hout = output[0].clone()
                rest = output[1:]
                hout[:, -1] = hin[:, -1]
                return (hout,) + rest
            hout = output.clone()
            hout[:, -1] = hin[:, -1]
            return hout

        hook = layer.register_forward_hook(mk)
    out = model(**inputs)
    if hook is not None:
        hook.remove()
    logits = out.logits[0, -1].float()
    lp = torch.log_softmax(logits, dim=-1)
    return lp[tc_id].item()


def main():
    model, tok = H.load_model()
    H.tok_global = tok
    tc_id = tok.convert_tokens_to_ids("<tool_call>")
    items = load_arith()
    print(f"{len(items)} arith items")
    L = len(model.model.layers)

    base = [final_tc_logp(model, tok, t, tc_id) for t in items]
    print("baseline logP:", [round(b, 2) for b in base])

    drops = np.zeros((len(items), L))
    for k, t in enumerate(items):
        for l in range(L):
            lp = final_tc_logp(model, tok, t, tc_id, bypass_layer=l)
            drops[k, l] = base[k] - lp
        print(f"  item {k+1}/{len(items)} done", flush=True)

    json.dump({"baseline": base, "drops": drops.tolist()},
              open("out/patch_scan.json", "w"))

    mean = drops.mean(0)
    se = drops.std(0) / np.sqrt(len(items))
    print("\nper-layer mean drop in logP(<tool_call>) when bypassed:")
    for l in range(L):
        bar = "#" * int(max(mean[l], 0) * 3)
        print(f"  layer {l:2d}: {mean[l]:+6.2f} {bar}")

    x = np.arange(L)
    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=130)
    fig.patch.set_facecolor("#1a1a1a")
    ax.set_facecolor("#1a1a1a")
    ax.bar(x, mean, yerr=se, color="#ff9f40", alpha=0.9)
    ax.axhline(0, color="#777", lw=1)
    ax.set_xlabel("bypassed layer", color="white")
    ax.set_ylabel("drop in final logP(<tool_call>)", color="white")
    ax.set_title("which layers are causally necessary for the call decision "
                 "(layer bypass at decision position, arith items)",
                 color="white", fontsize=10)
    ax.tick_params(colors="white")
    ax.grid(alpha=0.2, color="#888")
    for s in ax.spines.values():
        s.set_color("#555")
    plt.tight_layout()
    plt.savefig("out/patch_scan.png", facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    print("png -> out/patch_scan.png")


if __name__ == "__main__":
    main()
