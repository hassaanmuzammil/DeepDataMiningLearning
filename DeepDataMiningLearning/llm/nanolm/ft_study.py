"""Tables and curves for a sweep of nanolm.finetune runs (SFT or DPO), mean over seeds.

    python -m nanolm.ft_study outputs/nanolm/sweeps/llm_sft_size --kind sft --order n500 n2000 n8000 \
        --ref n2000 --figdir <dir> --outdir <dir> --prefix sft_size
    python -m nanolm.ft_study outputs/nanolm/sweeps/llm_dpo_beta --kind dpo --order beta0.05 beta0.1 beta0.5 ...

SFT : held-out answer loss (nats/token) before / after, the best periodic value and its step, passes over
      the training set, train-vs-held-out gap; paired differences vs. --ref (same seeds).
DPO : held-out implicit-reward accuracy and margin before / after, margin / beta (the log-ratio difference
      [log pi/ref (y_w) - log pi/ref (y_l)] in nats, comparable across betas), and the fraction of pairs
      the policy itself prefers (per-token log-probability). Standard error of an accuracy on n pairs:
      sqrt(p(1-p)/n).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def load(root: Path):
    runs = []
    for mf in sorted(root.glob("*/metrics.json")):
        m = json.loads(mf.read_text())
        cfg = (mf.parent / "config.yaml").read_text()
        import yaml
        c = yaml.safe_load(cfg)
        ev = pd.read_json(mf.parent / "eval_log.jsonl", lines=True)
        tr = pd.read_json(mf.parent / "train_log.jsonl", lines=True)
        runs.append({"name": m["name"], "seed": m["seed"], "m": m, "cfg": c, "ev": ev, "tr": tr})
    return runs


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.4f} ± {x.std(ddof=1) if len(x) > 1 else 0:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--kind", choices=["sft", "dpo"], required=True)
    ap.add_argument("--order", nargs="*", default=None)
    ap.add_argument("--ref", default="")
    ap.add_argument("--figdir", default="")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--prefix", default="")
    args = ap.parse_args(argv)
    runs = load(Path(args.root))
    names = args.order or sorted({r["name"] for r in runs})
    by = {n: [r for r in runs if r["name"] == n] for n in names}
    prefix = args.prefix or args.kind
    L = []
    if args.kind == "sft":
        L += ["| setting | n_train | passes | trainable params | held-out loss before | **after** (mean ± std) | per seed | best (step) | final train loss | gap (held-out − train) | time / run |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n in names:
            rs = by[n]
            m0 = rs[0]["m"]
            c = rs[0]["cfg"]
            seen = c["train"]["steps"] * c["train"]["batch_size"] * c["train"]["grad_accum"]
            after = [r["m"]["after_val_response_nll"] for r in rs]
            best = [(r["ev"].val_response_nll.min(), int(r["ev"].step[r["ev"].val_response_nll.idxmin()])) for r in rs]
            trl = [r["tr"].loss.tail(3).mean() for r in rs]
            L.append(f"| {n} | {m0['n_train_examples']:,} | {seen / m0['n_train_examples']:.1f} | {m0['trainable_params'] / 1e6:.2f}M | "
                     f"{m0['before_val_response_nll']:.4f} | **{ms(after)}** | {' / '.join(f'{a:.4f}' for a in after)} | "
                     f"{' / '.join(f'{b:.4f} ({s})' for b, s in best)} | {np.mean(trl):.3f} | {np.mean(after) - np.mean(trl):+.3f} | "
                     f"{np.mean([r['m']['train_time_sec'] for r in rs]) / 60:.1f} min |")
        metric = "after_val_response_nll"
    else:
        L += ["| β | reward acc before | **reward acc after** (± SE) | per seed | margin after | margin / β (nats) | policy prefers y_w (before → after) | final train loss | time / run |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n in names:
            rs = by[n]
            beta = rs[0]["cfg"]["train"]["dpo_beta"]
            nv = rs[0]["m"]["n_val_examples"]
            acc = [r["m"]["after_val_reward_acc"] for r in rs]
            mar = [r["m"]["after_val_reward_margin"] for r in rs]
            pa = np.mean(acc)
            L.append(f"| {beta} | {np.mean([r['m']['before_val_reward_acc'] for r in rs]):.3f} | **{pa:.3f} ± {math.sqrt(pa * (1 - pa) / nv):.3f}** | "
                     f"{' / '.join(f'{a:.3f}' for a in acc)} | {ms(mar)} | {np.mean(mar) / beta:.2f} ± {np.std(np.array(mar) / beta, ddof=1):.2f} | "
                     f"{np.mean([r['m']['before_val_policy_prefers_chosen'] for r in rs]):.3f} → {ms([r['m']['after_val_policy_prefers_chosen'] for r in rs])} | "
                     f"{np.mean([r['tr'].loss.tail(3).mean() for r in rs]):.3f} | {np.mean([r['m']['train_time_sec'] for r in rs]) / 60:.1f} min |")
        metric = "after_val_reward_acc"
    if args.ref:
        ref = {r["seed"]: r["m"][metric] for r in by[args.ref]}
        L += ["", f"| B − {args.ref} ({metric}) | per seed | mean |", "|---|---:|---:|"]
        for n in names:
            if n == args.ref:
                continue
            d = [r["m"][metric] - ref[r["seed"]] for r in by[n] if r["seed"] in ref]
            L.append(f"| {n} | {' / '.join(f'{x:+.4f}' for x in d)} | {np.mean(d):+.4f} |")
    txt = "\n".join(L)
    print(txt)
    if args.outdir:
        o = Path(args.outdir)
        o.mkdir(parents=True, exist_ok=True)
        (o / f"{prefix}.md").write_text(txt + "\n")
        rows = []
        for r in runs:
            rows.append({"name": r["name"], "seed": r["seed"], **{k: v for k, v in r["m"].items() if isinstance(v, (int, float, str))}})
        pd.DataFrame(rows).to_csv(o / f"{prefix}_runs.csv", index=False)

    if args.figdir:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .viz import MUTED, SERIES, style
        style()
        Path(args.figdir).mkdir(parents=True, exist_ok=True)

        def band(ax, n, i, col, before_key, transform=lambda r, v: v, label=None, ls="-"):
            rs = by[n]
            steps = [0] + list(rs[0]["ev"].step)
            ys = np.array([[transform(r, r["m"][before_key])] + [transform(r, v) for v in r["ev"][col]] for r in rs])
            ax.plot(steps, ys.mean(0), color=SERIES[i], marker="o", markersize=3.5, label=label or n, ls=ls)
            if len(rs) > 1:
                ax.fill_between(steps, ys.min(0), ys.max(0), color=SERIES[i], alpha=0.18, lw=0)

        if args.kind == "sft":
            fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
            for i, n in enumerate(names):
                band(axes[0], n, i, "val_response_nll", "before_val_response_nll", label=f"{n} held-out")
                tr = pd.concat([r["tr"] for r in by[n]]).groupby("step").loss.mean()
                axes[0].plot(tr.index, tr.values, color=SERIES[i], lw=1, alpha=0.6, ls=":", label=f"{n} train")
            axes[0].set_xlabel("optimizer step (16 examples / step)")
            axes[0].set_ylabel("answer loss (nats / answer token)")
            axes[0].legend(fontsize=7.5, ncol=2)
            axes[0].set_title("SFT loss: held-out (solid, mean of 2 seeds)\nand train (dotted)", loc="left", fontsize=9.5)
            ax = axes[1]
            for i, n in enumerate(names):
                vals = [r["m"]["after_val_response_nll"] for r in by[n]]
                ax.bar(i, np.mean(vals), color=SERIES[i], yerr=np.std(vals, ddof=1) if len(vals) > 1 else 0, capsize=4)
                ax.scatter([i] * len(vals), vals, color="k", s=10, zorder=3)
            ax.axhline(by[names[0]][0]["m"]["before_val_response_nll"], color=MUTED, ls="--", lw=1)
            ax.text(len(names) - 0.5, by[names[0]][0]["m"]["before_val_response_nll"], " before SFT", color=MUTED, fontsize=8, va="bottom", ha="right")
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names)
            lo = min(min(r["m"]["after_val_response_nll"] for r in rs) for rs in by.values())
            ax.set_ylim(lo - 0.05, by[names[0]][0]["m"]["before_val_response_nll"] + 0.05)
            ax.set_ylabel("final held-out answer loss (nats / token)")
            ax.set_title("Final held-out loss\n(dots = seeds, bar = mean ± std)", loc="left", fontsize=9.5)
        else:
            fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
            for i, n in enumerate(names):
                beta = by[n][0]["cfg"]["train"]["dpo_beta"]
                band(axes[0], n, i, "val_reward_acc", "before_val_reward_acc", label=f"β = {beta}")
                band(axes[1], n, i, "val_reward_margin", "before_val_reward_margin", label=f"β = {beta}")
                band(axes[2], n, i, "val_reward_margin", "before_val_reward_margin",
                     transform=lambda r, v: v / r["cfg"]["train"]["dpo_beta"], label=f"β = {beta}")
                band(axes[0], n, i, "val_policy_prefers_chosen", "before_val_policy_prefers_chosen", label="_nolegend_", ls=":")
            nv = by[names[0]][0]["m"]["n_val_examples"]
            axes[0].axhline(0.5, color=MUTED, ls="--", lw=1)
            axes[0].text(1, 0.5 + 0.005, f"chance (±2 SE = ±{2 * math.sqrt(0.25 / nv):.3f} at n = {nv})", color=MUTED, fontsize=7.5)
            axes[0].set_ylabel("held-out fraction")
            axes[0].set_title("reward accuracy (solid) and policy prefers y_w (dotted)", loc="left", fontsize=9.5)
            axes[1].set_ylabel("mean implicit-reward margin β·Δ")
            axes[1].set_title("held-out reward margin", loc="left", fontsize=9.5)
            axes[2].set_ylabel("margin / β (nats)")
            axes[2].set_title("margin / β: how far the log-ratios moved", loc="left", fontsize=9.5)
            for ax in axes:
                ax.set_xlabel("optimizer step (8 pairs / step)")
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(Path(args.figdir) / f"{prefix}_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[ft_study] {Path(args.figdir) / (prefix + '_curves.png')}")


if __name__ == "__main__":
    main()
