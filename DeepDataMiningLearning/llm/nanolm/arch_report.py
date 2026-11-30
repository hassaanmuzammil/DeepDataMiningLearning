"""Read an architecture from config.json: parameters per component and the KV cache, no weights needed.

    python -m nanolm.arch_report Qwen/Qwen3.5-2B Qwen/Qwen3-1.7B --contexts 32768 262144 --figdir <dir>

For every model the module tree is built on PyTorch's `meta` device from its (text) config, and every
parameter is assigned to one component by name. The per-token decode cache is computed from the config:

  full-attention layer : 2 (K and V) * n_kv_heads * head_dim * bytes          per token, grows with context
  Gated DeltaNet layer : n_v_heads * d_k * d_v * 4 B (fp32 recurrent state)    fixed, independent of context
                         + conv_dim * (kernel - 1) * bytes (short-conv state)

`--all-full` adds a counterfactual: the first model with every layer turned into a full-attention layer
(same heads/head_dim as its real full-attention layers), to isolate what the hybrid layout saves.
Writes arch_params.md / arch_kv.md (and .csv) and two figures (arch_params.png, arch_kv_cache.png).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

COMPONENTS = ["embedding / output", "full attn: Q (+gate)", "full attn: K,V", "full attn: O", "linear attn: in-proj qkv",
              "linear attn: in-proj z (gate)", "linear attn: out-proj", "linear attn: conv/a/b/decay", "MLP", "norms"]


def component(name: str) -> str:
    if "embed" in name or "lm_head" in name:
        return "embedding / output"
    if "linear_attn" in name:
        if "in_proj_qkv" in name:
            return "linear attn: in-proj qkv"
        if "in_proj_z" in name:
            return "linear attn: in-proj z (gate)"
        if "out_proj" in name:
            return "linear attn: out-proj"
        return "linear attn: conv/a/b/decay"
    if "self_attn" in name:
        if "q_proj" in name:
            return "full attn: Q (+gate)"
        if "k_proj" in name or "v_proj" in name:
            return "full attn: K,V"
        if "o_proj" in name:
            return "full attn: O"
        return "norms"                      # q_norm / k_norm
    if "mlp" in name:
        return "MLP"
    return "norms"


def text_config(name: str):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    return getattr(cfg, "text_config", cfg)


def param_breakdown(tc) -> dict:
    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(tc)
    g = {k: 0 for k in COMPONENTS}
    for n, p in m.named_parameters():       # tied embeddings appear once
        g[component(n)] += p.numel()
    g["total"] = sum(g[k] for k in COMPONENTS)
    return g


def layer_types(tc) -> list[str]:
    lt = getattr(tc, "layer_types", None)
    return list(lt) if lt else ["full_attention"] * tc.num_hidden_layers


def cache(tc, ctx: int, kv_bytes: int = 2, all_full: bool = False) -> dict:
    types = ["full_attention"] * len(layer_types(tc)) if all_full else layer_types(tc)
    n_full = sum(t == "full_attention" for t in types)
    n_lin = len(types) - n_full
    hd = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
    per_tok = n_full * 2 * tc.num_key_value_heads * hd * kv_bytes
    lin = 0
    if n_lin:
        dk, dv = tc.linear_key_head_dim, tc.linear_value_head_dim
        nk, nv = tc.linear_num_key_heads, tc.linear_num_value_heads
        state = nv * dk * dv * 4                                 # recurrent state kept in fp32
        conv = (2 * nk * dk + nv * dv) * (tc.linear_conv_kernel_dim - 1) * kv_bytes
        lin = n_lin * (state + conv)
    return {"n_full": n_full, "n_linear": n_lin, "kv_bytes_per_token": per_tok, "kv_bytes": per_tok * ctx,
            "linear_state_bytes": lin, "total_bytes": per_tok * ctx + lin}


def main(argv=None):
    ap = argparse.ArgumentParser(description="parameters per component + KV cache from config.json")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--contexts", type=int, nargs="+", default=[32768, 262144])
    ap.add_argument("--all-full", action="store_true", help="add the first model with all layers full attention")
    ap.add_argument("--figdir", default="")
    ap.add_argument("--outdir", default="")
    args = ap.parse_args(argv)
    rows, kv = [], []
    cfgs = [(m.split("/")[-1], text_config(m), False) for m in args.models]
    if args.all_full:
        cfgs.insert(1, (cfgs[0][0] + " (all full attn)", cfgs[0][1], True))
    for label, tc, af in cfgs:
        if not af:
            g = param_breakdown(tc)
            hd = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
            types = layer_types(tc)
            rows.append({"model": label, **g, "layers": len(types),
                         "full/linear": f"{sum(t == 'full_attention' for t in types)}/{sum(t != 'full_attention' for t in types)}",
                         "hidden": tc.hidden_size, "mlp": tc.intermediate_size,
                         "q/kv heads x dim": f"{tc.num_attention_heads}/{tc.num_key_value_heads} x {hd}",
                         "vocab": tc.vocab_size, "tied": bool(getattr(tc, "tie_word_embeddings", False)),
                         "native ctx": tc.max_position_embeddings})
        weights = next(r["total"] for r in rows if label.startswith(r["model"])) * 2      # bf16 weights
        for ctx in args.contexts:
            c = cache(tc, ctx, all_full=af)
            kv.append({"model": label, "context": ctx, **c, "weights_bytes": weights})

    out = Path(args.outdir) if args.outdir else None
    lines = ["| component | " + " | ".join(r["model"] for r in rows) + " |", "|---|" + "---:|" * len(rows)]
    for k in COMPONENTS + ["total"]:
        if all(r[k] == 0 for r in rows):
            continue
        cells = [f"{r[k] / 1e6:.1f}M ({100 * r[k] / r['total']:.0f}%)" if k != "total" else f"**{r[k] / 1e6:.1f}M**" for r in rows]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    for k in ["layers", "full/linear", "hidden", "mlp", "q/kv heads x dim", "vocab", "tied", "native ctx"]:
        lines.append(f"| {k} | " + " | ".join(str(r[k]) for r in rows) + " |")
    ptab = "\n".join(lines)
    klines = ["| model | full / linear layers | KV per token | context | KV cache (bf16) | linear-attn state | total cache | cache / weights |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in kv:
        klines.append(f"| {r['model']} | {r['n_full']} / {r['n_linear']} | {r['kv_bytes_per_token'] / 1024:.0f} KiB | {r['context']:,} | "
                      f"{r['kv_bytes'] / 2**30:.2f} GiB | {r['linear_state_bytes'] / 2**20:.1f} MiB | "
                      f"**{r['total_bytes'] / 2**30:.2f} GiB** | {r['total_bytes'] / r['weights_bytes']:.2f}x |")
    ktab = "\n".join(klines)
    print(ptab, "\n\n", ktab)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "arch_params.md").write_text(ptab + "\n")
        (out / "arch_kv.md").write_text(ktab + "\n")
        (out / "arch.json").write_text(json.dumps({"params": rows, "kv": kv}, indent=1, default=str))

    if args.figdir:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from .viz import INK2, MUTED, SERIES, SURFACE, style
        style()
        fd = Path(args.figdir)
        fd.mkdir(parents=True, exist_ok=True)
        # parameters per component (stacked bars)
        colors = {"embedding / output": "#2a78d6", "full attn: Q (+gate)": "#eb6834", "full attn: K,V": "#f29a6b",
                  "full attn: O": "#f7c6a8", "linear attn: in-proj qkv": "#008300", "linear attn: in-proj z (gate)": "#1baf7a",
                  "linear attn: out-proj": "#7fd3b0", "linear attn: conv/a/b/decay": "#c9ecdc", "MLP": "#6250d6", "norms": "#c9c9c9"}
        fig, ax = plt.subplots(figsize=(9, 0.75 * len(rows) + 1.6))
        for r_i, r in enumerate(rows):
            left = 0
            for i, k in enumerate(COMPONENTS):
                v = r[k] / 1e6
                if v <= 0:
                    continue
                ax.barh(r_i, v, left=left, color=colors[k], height=0.6, edgecolor=SURFACE, linewidth=1.5, label=k)
                left += v
            ax.text(left + 15, r_i, f"{left:.0f}M", va="center", fontsize=8, color=INK2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r["model"] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel("parameters (millions; language model only, tied embedding counted once)")
        h, l = ax.get_legend_handles_labels()
        u = dict(zip(l, h))
        ax.legend(u.values(), u.keys(), fontsize=7.5, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.25))
        ax.grid(axis="y", visible=False)
        ax.set_title("Parameters per component, from config.json (meta device)", loc="left")
        fig.savefig(fd / "arch_params.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        # cache vs context
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ctxs = np.logspace(np.log10(1024), np.log10(262144), 60)
        curves = {}                                   # models with identical caches share one line
        for label, tc, af in cfgs:
            ys = tuple(round(cache(tc, int(c), all_full=af)["total_bytes"] / 2**30, 6) for c in ctxs)
            curves.setdefault(ys, []).append((label, af))
        for i, (ys, labs) in enumerate(curves.items()):
            ax.plot(ctxs, ys, color=SERIES[i], ls="--" if labs[0][1] else "-", label=" = ".join(l for l, _ in labs))
        for k, r in enumerate(rows[:2]):              # weight size of the main pair, for scale
            w = r["total"] * 2 / 2**30
            ax.axhline(w, color=MUTED, lw=0.7, ls=":")
            ax.text(1100, w, f"{r['model']} weights", fontsize=7, color=MUTED, va="bottom" if k == 0 else "top")
        for c in args.contexts:
            ax.axvline(c, color=MUTED, lw=0.8)
            ax.text(c, ax.get_ylim()[1] * 0.97 if False else 0.02, f" {c:,}", color=MUTED, fontsize=8,
                    transform=ax.get_xaxis_transform())
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("context length (tokens, log scale)")
        ax.set_ylabel("decode cache per sequence (GiB, bf16, log)")
        ax.legend(fontsize=8, loc="upper left")
        ax.set_title("KV cache + linear-attention state vs. context\n(dotted: bf16 weight size, for scale)", loc="left")
        fig.savefig(fd / "arch_kv_cache.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[arch] figures -> {fd}")


if __name__ == "__main__":
    main()
