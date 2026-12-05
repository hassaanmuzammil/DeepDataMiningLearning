"""HW 4 analysis: leave-one-out additivity, sliding-window stride, and bytes (bits x compressor).

    python -m nanolm.golf_study \
        --single outputs/nanolm/sweeps/laptop_golf_single --loo outputs/nanolm/sweeps/laptop_golf_loo \
        --map deeper8_int6:no_deeper8_int6 xsa3:no_xsa leaky_relu2:no_leaky_relu2 \
              value_residual:no_value_residual canon4:no_canon depth_recur:no_depth_recur mtp1_w01:no_mtp \
        --figdir docs/lm_from_scratch_part4/figures --outdir docs/lm_from_scratch_part4/results/golf

Sign convention everywhere: an effect is "bpb with the technique − bpb without it", so negative = it helps.
- single effect   = bpb(baseline + i) − bpb(baseline)       (laptop_golf_single, per seed)
- in-stack effect = bpb(stack) − bpb(stack − i)              (laptop_golf_loo, per seed)
Both are computed per seed and then averaged; p is a paired t-test over the 3 seeds. "resolved" =
same sign on every seed and |mean| > 2x the noise floor (median seed std of the sweep it comes from).

Reads `compress.json` (written by `nanolm.compress`) in the baseline and stack run directories for the
stride and bytes tables. Writes loo_additivity.md, stride.md, bytes.md (+ .csv) to --outdir and
golf_loo_vs_single.png, golf_stride.png, golf_bytes.png to --figdir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paired_diffs import ttest


def load(root: str) -> pd.DataFrame:
    rows = []
    for mf in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(mf.read_text())
        rows.append({k: m.get(k) for k in ("name", "seed", "val_bpb", "sliding_bpb", "quant_val_bpb",
                                            "artifact_bytes", "params", "train_time_sec", "quant_bits")}
                    | {"dir": str(mf.parent)})
    if not rows:
        raise SystemExit(f"no runs under {root}")
    return pd.DataFrame(rows)


def piv(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    return df.pivot_table(index="seed", columns="name", values=metric)


def noise_floor(P: pd.DataFrame) -> float:
    return float(np.nanmedian(P.std(ddof=1).values))


def stats(d: np.ndarray, noise: float) -> dict:
    same = len(d) > 0 and (np.all(d < 0) or np.all(d > 0))
    return {"mean": float(d.mean()), "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0, "seeds": d,
            "p": ttest(d), "resolved": bool(same and abs(d.mean()) > 2 * noise), "same_sign": bool(same)}


def fmt_seeds(d) -> str:
    return " / ".join(f"{x:+.4f}" for x in d)


def verdict(s: dict) -> str:
    if s["resolved"]:
        return "**helps**" if s["mean"] < 0 else "**hurts**"
    return "consistent, < 2× noise" if s["same_sign"] else "no effect (mixed signs)"


def main(argv=None):
    ap = argparse.ArgumentParser(description="HW 4: leave-one-out additivity, stride and bytes tables")
    ap.add_argument("--single", required=True, help="single-technique sweep dir (has `baseline`)")
    ap.add_argument("--loo", required=True, help="leave-one-out sweep dir (has `stack`)")
    ap.add_argument("--map", nargs="+", required=True, help="single_name:loo_name for each technique")
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--stack", default="stack")
    ap.add_argument("--figdir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args(argv)

    figdir, outdir = Path(args.figdir), Path(args.outdir)
    figdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    S, L = load(args.single), load(args.loo)
    pairs = [m.split(":", 1) for m in args.map]

    out = ["# Leave-one-out vs. single-technique effects", "",
           "Effect = bpb(with the technique) − bpb(without it); negative = helps. Per seed, then averaged.", ""]
    rows = []
    for metric in ("val_bpb", "quant_val_bpb"):
        PS, PL = piv(S, "val_bpb"), piv(L, metric)
        nS, nL = noise_floor(PS), noise_floor(PL)
        lab = {"val_bpb": "val_bpb (non-overlapping windows, before quantization)",
               "quant_val_bpb": "final metric: quant_val_bpb (int-N + lzma round trip, sliding stride 64)"}[metric]
        out += [f"## In-stack metric: {lab}", "",
                f"Noise floor: single sweep {nS:.4f} (val_bpb), leave-one-out sweep {nL:.4f} ({metric}).", "",
                "| technique | single effect (val_bpb) | p | verdict | in-stack effect | per seed | p | verdict | in-stack / single |",
                "|---|---:|---:|---|---:|---|---:|---|---:|"]
        sum_single = np.zeros(len(PS.index))
        for single, loo in pairs:
            cs = PS[[args.baseline, single]].dropna()
            s1 = stats((cs[single] - cs[args.baseline]).values, nS)
            cl = PL[[args.stack, loo]].dropna()
            s2 = stats((cl[args.stack] - cl[loo]).values, nL)
            ratio = s2["mean"] / s1["mean"] if s1["mean"] != 0 else float("nan")
            out.append(f"| `{single}` / `{loo}` | {s1['mean']:+.4f} ± {s1['std']:.4f} | {s1['p']:.3f} | {verdict(s1)} "
                       f"| {s2['mean']:+.4f} ± {s2['std']:.4f} | {fmt_seeds(s2['seeds'])} | {s2['p']:.3f} "
                       f"| {verdict(s2)} | {ratio:.2f} |")
            rows.append({"metric": metric, "technique": single, "loo_run": loo, "single_mean": s1["mean"],
                         "single_std": s1["std"], "single_p": s1["p"], "single_resolved": s1["resolved"],
                         "stack_mean": s2["mean"], "stack_std": s2["std"], "stack_p": s2["p"],
                         "stack_resolved": s2["resolved"], "ratio": ratio})
            sum_single = sum_single + (cs[single] - cs[args.baseline]).reindex(PS.index).fillna(0).values
        # total: the stack vs. the baseline on the same metric family
        if metric == "val_bpb":
            tot = (PL[args.stack] - PS[args.baseline]).dropna()
            sum_loo = sum(r["stack_mean"] for r in rows if r["metric"] == metric)
            out += ["", f"- Σ single effects: **{sum_single.mean():+.4f}** (per seed {fmt_seeds(sum_single)})",
                    f"- Σ in-stack (leave-one-out) effects: **{sum_loo:+.4f}**",
                    f"- measured total, stack − baseline (val_bpb, same seeds): **{tot.mean():+.4f}** ± "
                    f"{tot.std(ddof=1):.4f} (per seed {fmt_seeds(tot.values)}, p = {ttest(tot.values):.3g})",
                    f"- measured / Σ single = {tot.mean() / sum_single.mean():.2f}"]
        out.append("")
    # the final metric relative to the baseline's own final-style number (sliding stride 64 from compress.json)
    md = "\n".join(out) + "\n"
    (outdir / "loo_additivity.md").write_text(md)
    pd.DataFrame(rows).to_csv(outdir / "loo_additivity.csv", index=False)
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- figure: single vs. in-stack effect -------------------------------------------------------------
    R = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, metric, title in ((axes[0], "val_bpb", "in-stack effect on val_bpb"),
                              (axes[1], "quant_val_bpb", "in-stack effect on final metric (quant + sliding)")):
        r = R[R.metric == metric].reset_index(drop=True)
        y = np.arange(len(r))
        ax.barh(y - 0.2, r.single_mean, 0.38, xerr=r.single_std, capsize=3, color="#9ecae1",
                label="alone, on the baseline")
        ax.barh(y + 0.2, r.stack_mean, 0.38, xerr=r.stack_std, capsize=3, color="#08519c",
                label="inside the stack (leave-one-out)")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(r.technique, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Δ bpb from adding the technique (negative = helps)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, frameon=False)
    fig.text(0.5, 0.005, "bars: mean of 3 seeds, whiskers: seed std", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(figdir / "golf_loo_vs_single.png", dpi=130)
    plt.close(fig)

    # --- stride and bytes from compress.json ----------------------------------------------------------
    def comp(df, name):
        out = []
        for d in df[df.name == name].dir:
            f = Path(d) / "compress.json"
            if f.exists():
                out.append((int(df[df.dir == d].seed.iloc[0]), json.loads(f.read_text())))
        return out

    groups = {"baseline (L5)": comp(S, args.baseline), "final stack": comp(L, args.stack)}
    st_rows, q_rows = [], []
    for g, items in groups.items():
        for seed, c in items:
            for s in c["stride"]:
                st_rows.append({"model": g, "seed": seed, **s})
            for q in c["quant"]:
                q_rows.append({"model": g, "seed": seed, **q})
    if st_rows:
        T = pd.DataFrame(st_rows)
        t = T.groupby(["model", "stride"], sort=False).agg(bpb=("bpb", "mean"), bpb_std=("bpb", "std"),
                                                             sec=("sec", "mean"), n=("seed", "nunique")).reset_index()
        t["delta_vs_stride0"] = t.bpb - t.groupby("model").bpb.transform(lambda x: x.iloc[0])
        t.to_csv(outdir / "stride.csv", index=False)
        lines = ["| model | stride | val bpb (mean ± std) | Δ vs. stride 0 | eval time | seeds |",
                 "|---|---:|---:|---:|---:|---:|"]
        for _, r in t.iterrows():
            lines.append(f"| {r.model} | {r.stride} | {r.bpb:.4f} ± {r.bpb_std:.4f} | {r.delta_vs_stride0:+.4f} "
                         f"| {r.sec:.1f} s | {r.n} |")
        (outdir / "stride.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for g in t.model.unique():
            r = t[t.model == g]
            x = [512 if s == 0 else s for s in r.stride]  # stride 0 = non-overlapping = stride 512
            ax.errorbar(x, r.bpb, yerr=r.bpb_std, marker="o", capsize=3, label=g)
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 128, 256, 512])
        ax.set_xticklabels(["64", "128", "256", "512\n(non-overlapping)"])
        ax.invert_xaxis()
        ax.set_xlabel("evaluation stride (tokens; context = 512)")
        ax.set_ylabel("val bits-per-byte (first 2.1M val tokens)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / "golf_stride.png", dpi=130)
        plt.close(fig)
    if q_rows:
        Q = pd.DataFrame(q_rows)
        q = Q.groupby(["model", "bits", "compressor"], sort=False).agg(
            MB=("bytes", lambda x: x.mean() / 1e6), MB_max=("bytes", lambda x: x.max() / 1e6),
            bits_per_param=("bits_per_param", "mean"), bpb=("bpb", "mean"), bpb_std=("bpb", "std"),
            gap=("gap", "mean"), gap_std=("gap", "std"), n=("seed", "nunique")).reset_index()
        q.to_csv(outdir / "bytes.csv", index=False)
        code = {g: float(np.mean([json.loads((Path(c["run_dir"]) / "metrics.json").read_text())["code_bytes"]
                                  for _, c in items])) for g, items in groups.items() if items}
        lines = ["Artifact = compressed model + code bytes "
                 + ", ".join(f"({g}: {v / 1e3:.1f} kB code)" for g, v in code.items())
                 + "; budget 6.5 MB. Round-trip bpb is measured with non-overlapping windows "
                   "(stride 0), so the gap is the cost of quantization alone.", "",
                 "| model | bits | compressor | model MB | artifact MB (max over seeds) | bits/param | round-trip bpb | quantization cost (bpb) | fits 6.5 MB |",
                 "|---|---:|---|---:|---:|---:|---:|---:|:---:|"]
        for _, r in q.iterrows():
            art = r.MB_max + code.get(r.model, 0) / 1e6
            lines.append(f"| {r.model} | {r.bits} | {r.compressor} | {r.MB:.3f} | {art:.3f} | {r.bits_per_param:.2f} "
                         f"| {r.bpb:.4f} ± {r.bpb_std:.4f} | {r.gap:+.4f} ± {r.gap_std:.4f} | "
                         f"{'yes' if art <= 6.5 else 'no'} |")
        (outdir / "bytes.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        mk = {"lzma": "o", "zlib": "s"}
        for g, col in zip(q.model.unique(), ("#9e9e9e", "#08519c")):
            for comp_ in q.compressor.unique():
                r = q[(q.model == g) & (q.compressor == comp_)]
                ax.errorbar(r.MB, r.bpb, yerr=r.bpb_std, marker=mk.get(comp_, "^"), ls="-", color=col,
                            mfc=col if comp_ == "lzma" else "white", capsize=2, label=f"{g}, {comp_}")
                for _, rr in r.iterrows():
                    ax.annotate(f"int{rr.bits}", (rr.MB, rr.bpb), fontsize=7,
                                xytext=(4, 3) if comp_ == "lzma" else (4, -10), textcoords="offset points")
        ax.axvline(6.5, color="r", ls="--", lw=1, label="6.5 MB budget")
        ax.set_xlabel("compressed model size (MB)")
        ax.set_ylabel("round-trip val bpb (non-overlapping windows)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figdir / "golf_bytes.png", dpi=130)
        plt.close(fig)
    print(f"wrote {outdir}/{{loo_additivity,stride,bytes}}.md and {figdir}/golf_{{loo_vs_single,stride,bytes}}.png")


if __name__ == "__main__":
    main()
