"""One benchmark table + figure with standard errors and chance levels, and paired before/after differences.

    python -m nanolm.bench_table outputs/nanolm/benchmarks/small_models --bpb outputs/nanolm/sweeps/llm_eval_bpb \
        --models SmolLM2-135M SmolLM2-360M ... --figdir <dir> --outdir <dir> \
        --base-map Qwen2.5-0.5B-Inst=Qwen2.5-0.5B-Instruct

Score table: the primary metric of each task, its standard error sqrt(p(1-p)/n) (n = questions actually
scored, from lm_eval's n-samples), the chance level, and z = (p - chance) / SE. Cells with z < 2 are
marked as "not distinguishable from chance".

Alignment tax: every model named `<prefix>+<setting>-s<seed>` (e.g. SmolLM2-360M+SFT-n500-s1337) is
compared with its base model (`<prefix>`, or `--base-map prefix=base`) on the SAME questions, using lm_eval's
per-question logs (`log_samples: true`): d_i = score_i(after) - score_i(before), SE = std(d)/sqrt(n). Seeds are
averaged; the table also gives each seed's difference.

Two diagnostics (written to <outdir>/<prefix>_pairs.md and <prefix>_letter_bias.md):
  --pairs A:B ...       paired difference B - A on the questions both models answered, its SE, and how many
                        questions changed outcome ("flips")
  --letter-bias M ...   for multiple-choice tasks scored by answer letter (MMLU), the share of each letter
                        among the model's picks and among the gold answers
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY = {"arc_easy": ("acc_norm", "none"), "arc_challenge": ("acc_norm", "none"), "hellaswag": ("acc_norm", "none"),
           "mmlu": ("acc", "none"), "gsm8k": ("exact_match", "flexible-extract"), "ifeval": ("prompt_level_strict_acc", "none")}
LABEL = {"arc_easy": "ARC-Easy (acc_norm)", "arc_challenge": "ARC-Challenge (acc_norm)", "hellaswag": "HellaSwag (acc_norm)",
         "mmlu": "MMLU (acc, 0-shot)", "gsm8k": "GSM8K (5-shot, flexible EM)", "ifeval": "IFEval (prompt strict)"}
CHANCE = {"arc_easy": 0.25, "arc_challenge": 0.25, "hellaswag": 0.25, "mmlu": 0.25, "gsm8k": 0.0, "ifeval": float("nan")}


def load_model(d: Path) -> dict:
    """{task: {"p", "n", "items": {key: score}}} from every results_*.json / samples_*.jsonl under d."""
    out = {}
    for rf in d.rglob("results_*.json"):
        res = json.loads(rf.read_text())
        ns = res.get("n-samples", {})
        for task, (metric, filt) in PRIMARY.items():
            if task not in res["results"]:
                continue
            v = res["results"][task].get(f"{metric},{filt}")
            if task == "mmlu":
                n = sum(x["effective"] for k, x in ns.items() if k.startswith("mmlu_"))
            else:
                n = ns.get(task, {}).get("effective")
            items = {}
            for sf in rf.parent.glob("samples_*.jsonl"):
                sub = re.match(r"samples_(.+)_\d{4}-\d\d-\d\dT", sf.name)
                if not sub:
                    continue
                st = sub.group(1)
                if not (st == task or (task == "mmlu" and st.startswith("mmlu_"))):
                    continue
                for line in sf.read_text().split("\n"):
                    if not line.strip():
                        continue
                    s = json.loads(line)
                    if s.get("filter", "none") != filt or metric not in s:
                        continue
                    items[(st, s["doc_id"])] = float(s[metric])
            out[task] = {"p": v, "n": n, "items": items}
    return out


def se(p, n):
    return math.sqrt(p * (1 - p) / n) if n else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--bpb", default="", help="sweep dir of eval_bpb runs (run name = model name)")
    ap.add_argument("--models", nargs="*", default=None, help="models (rows) of the score table, in order")
    ap.add_argument("--base-map", nargs="*", default=[], help="prefix=base for the alignment-tax pairing")
    ap.add_argument("--figdir", default="")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--prefix", default="bench")
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B pairs for paired differences B - A")
    ap.add_argument("--letter-bias", nargs="*", default=[], help="models for the MMLU answer-letter distribution")
    ap.add_argument("--letter-task", default="mmlu")
    args = ap.parse_args(argv)
    root = Path(args.root)
    data = {d.name: load_model(d) for d in sorted(root.iterdir()) if d.is_dir()}
    bpb = {}
    if args.bpb:
        for mf in Path(args.bpb).glob("*/metrics.json"):
            m = json.loads(mf.read_text())
            bpb[m["name"]] = m["val_bpb"]
    tasks = [t for t in PRIMARY if any(t in v for v in data.values())]
    models = args.models or [m for m in data if "+" not in m]
    rows = []
    for m in models:
        for t in tasks:
            if t not in data.get(m, {}):
                continue
            c = data[m][t]
            s = se(c["p"], c["n"])
            ch = CHANCE[t]
            rows.append({"model": m, "task": t, "value": c["p"], "n": c["n"], "se": s, "chance": ch,
                         "z_vs_chance": (c["p"] - ch) / s if s and not math.isnan(ch) and s > 0 else float("nan")})
    df = pd.DataFrame(rows)
    # markdown score table
    hdr = "| model | FineWeb bpb | " + " | ".join(LABEL[t] for t in tasks) + " |"
    L = [hdr, "|---|---:|" + "---:|" * len(tasks)]
    for m in models:
        cells = []
        for t in tasks:
            r = df[(df.model == m) & (df.task == t)]
            if r.empty:
                cells.append("—")
                continue
            r = r.iloc[0]
            mark = "" if math.isnan(r.z_vs_chance) or r.z_vs_chance >= 2 else " †"
            cells.append(f"{100 * r.value:.1f} ± {100 * r.se:.1f}{mark}")
        L.append(f"| {m} | {bpb[m]:.3f} | " if m in bpb else f"| {m} | — | ")
        L[-1] += " | ".join(cells) + " |"
    L.append("| *chance* | — | " + " | ".join("—" if math.isnan(CHANCE[t]) else f"{100 * CHANCE[t]:.0f}" for t in tasks) + " |")
    L.append("| *n (questions)* | 570 kB | " + " | ".join(
        (f"{int(df[df.task == t].n.median()):,}" if (df.task == t).any() else "—") for t in tasks) + " |")
    score_md = "\n".join(L)
    print(score_md)

    # alignment tax
    bmap = dict(kv.split("=", 1) for kv in args.base_map)
    groups = defaultdict(dict)
    for m in data:
        g = re.match(r"(.+?)\+(.+)-s(\d+)$", m)
        if g:
            groups[(g.group(1), g.group(2))][int(g.group(3))] = m
    tax = []
    for (pre, setting), seeds in sorted(groups.items()):
        base = bmap.get(pre, pre)
        if base not in data:
            continue
        for t in tasks:
            if t not in data[base]:
                continue
            per = {}
            for sd, m in sorted(seeds.items()):
                if t not in data[m]:
                    continue
                a, b = data[m][t]["items"], data[base][t]["items"]
                keys = sorted(set(a) & set(b))
                if keys:
                    d = np.array([a[k] - b[k] for k in keys])
                    per[sd] = (d.mean(), d.std(ddof=1) / math.sqrt(len(d)), len(d))
                else:                                   # no per-question logs: unpaired difference
                    p1, p0 = data[m][t]["p"], data[base][t]["p"]
                    per[sd] = (p1 - p0, math.hypot(se(p1, data[m][t]["n"]), se(p0, data[base][t]["n"])), 0)
            if not per:
                continue
            mean = np.mean([v[0] for v in per.values()])
            sem = math.sqrt(sum(v[1] ** 2 for v in per.values())) / len(per)
            tax.append({"base": base, "setting": f"{pre}+{setting}", "task": t, "before": data[base][t]["p"],
                        "after_mean": np.mean([data[seeds[s]][t]["p"] for s in per]), "diff": mean, "paired_se": sem,
                        "per_seed": " / ".join(f"{100 * v[0]:+.1f}" for v in per.values()), "n": max(v[2] for v in per.values()),
                        "resolved": abs(mean) > 2 * sem and len({np.sign(v[0]) for v in per.values()}) == 1})
    tdf = pd.DataFrame(tax)
    tax_md = ""
    if len(tdf):
        L = ["| model | task | before | after (mean of seeds) | Δ (points) | paired SE | per seed | resolved? |",
             "|---|---|---:|---:|---:|---:|---:|:---:|"]
        for r in tdf.itertuples():
            L.append(f"| {r.setting} | {r.task} | {100 * r.before:.1f} | {100 * r.after_mean:.1f} | {100 * r.diff:+.1f} | "
                     f"{100 * r.paired_se:.1f} | {r.per_seed} | {'yes' if r.resolved else 'no'} |")
        tax_md = "\n".join(L)
        print("\n" + tax_md)
    if args.outdir:
        o = Path(args.outdir)
        o.mkdir(parents=True, exist_ok=True)
        df.to_csv(o / f"{args.prefix}_scores.csv", index=False)
        (o / f"{args.prefix}_scores.md").write_text(score_md + "\n\n† = within 2 standard errors of chance.\n")
        if len(tdf):
            tdf.to_csv(o / f"{args.prefix}_tax.csv", index=False)
            (o / f"{args.prefix}_tax.md").write_text(tax_md + "\n")

    extra = {}
    if args.pairs:
        L = ["| comparison (B − A) | task | n | Δ (points) | paired SE | flips |", "|---|---|---:|---:|---:|---:|"]
        for pr in args.pairs:
            a_name, b_name = pr.split(":", 1)
            for t in tasks:
                if t not in data.get(a_name, {}) or t not in data.get(b_name, {}):
                    continue
                A, B = data[a_name][t]["items"], data[b_name][t]["items"]
                keys = sorted(set(A) & set(B))
                if len(keys) < 2:
                    continue
                d = np.array([B[k] - A[k] for k in keys])
                L.append(f"| {b_name} − {a_name} | {t} | {len(d):,} | {100 * d.mean():+.1f} | "
                         f"{100 * d.std(ddof=1) / math.sqrt(len(d)):.1f} | {int((d != 0).sum()):,} |")
        extra["pairs"] = "\n".join(L)
    if args.letter_bias:
        letters = "ABCDEFGHIJ"
        L = None
        for m in args.letter_bias:
            picks, gold, n = defaultdict(int), defaultdict(int), 0
            for sf in (root / m).rglob(f"samples_{args.letter_task}*.jsonl"):
                for line in sf.read_text().split("\n"):
                    if not line.strip():
                        continue
                    smp = json.loads(line)
                    if smp.get("filter", "none") != "none":
                        continue
                    ll = [float(x[0]) for x in smp["filtered_resps"]]
                    picks[letters[int(np.argmax(ll))]] += 1
                    gold[letters[int(smp["target"])]] += 1
                    n += 1
            if not n:
                continue
            k = max(max(picks, default="A"), max(gold, default="A"))
            cols = letters[:letters.index(k) + 1]
            if L is None:
                L = ["| model | n | " + " | ".join(f"picks {c}" for c in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
                gold_row = "| *gold answers* | — | " + " | ".join(f"*{100 * gold[c] / n:.1f}%*" for c in cols) + " |"
            L.append(f"| {m} | {n:,} | " + " | ".join(f"{100 * picks[c] / n:.1f}%" for c in cols) + " |")
        if L:
            extra["letter_bias"] = "\n".join(L + [gold_row])
    for k, v in extra.items():
        print("\n" + v)
        if args.outdir:
            Path(args.outdir).mkdir(parents=True, exist_ok=True)
            (Path(args.outdir) / f"{args.prefix}_{k}.md").write_text(v + "\n")

    if args.figdir:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .viz import INK2, SERIES, style
        style()
        ncol = 3
        nrow = math.ceil(len(tasks) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(13, 0.32 * len(models) * nrow + 1.4 * nrow), squeeze=False)
        for k, t in enumerate(tasks):
            ax = axes[k // ncol][k % ncol]
            d = df[df.task == t].set_index("model")
            ms = [m for m in models]
            vals = np.array([d.value.get(m, np.nan) for m in ms])
            errs = np.array([1.96 * d.se.get(m, np.nan) for m in ms])
            cols = [SERIES[1] if ("Instruct" in m or m == "Qwen3.5-0.8B") else SERIES[0] for m in ms]
            ax.barh(range(len(ms)), 100 * vals, xerr=100 * errs, color=cols, height=0.65,
                    error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
            for j, (v, e) in enumerate(zip(vals, errs)):
                if not np.isnan(v):
                    ax.text(100 * (v + e) + 1, j, f"{100 * v:.1f}", va="center", fontsize=7, color=INK2)
                else:
                    ax.text(0.5, j, "not run", va="center", fontsize=7, color=INK2, style="italic")
            ch = CHANCE[t]
            if not math.isnan(ch) and ch > 0:
                ax.axvline(100 * ch, color=SERIES[7], ls="--", lw=1.2)
                ax.text(100 * ch, len(ms) - 0.6, " chance", color=SERIES[7], fontsize=7.5, va="bottom")
            ax.set_yticks(range(len(ms)))
            ax.set_yticklabels(ms if k % ncol == 0 else [""] * len(ms), fontsize=8)
            ax.invert_yaxis()
            hi = np.nanmax(100 * (vals + errs))
            ax.set_xlim(0, max(10, min(100, hi * 1.18)))
            ax.set_xlabel("score (%)")
            ax.grid(axis="y", visible=False)
            ax.set_title(LABEL[t], loc="left", fontsize=9.5)
        for k in range(len(tasks), nrow * ncol):
            axes[k // ncol][k % ncol].axis("off")
        fig.suptitle("Small models on release-style benchmarks (lm-evaluation-harness 0.4.13; blue = base, orange = instruct; "
                     "error bars = 95% CI, 1.96·sqrt(p(1-p)/n))", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        Path(args.figdir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(args.figdir) / f"{args.prefix}_scores.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        if len(tdf):
            nb = tdf.base.nunique()
            fig, axes = plt.subplots(1, nb, figsize=(7 * nb, 3.8), squeeze=False)
            for ax, (base, sub) in zip(axes[0], tdf.groupby("base", sort=False)):
                sets = sorted(dict.fromkeys(sub.setting), key=lambda x: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", x)])
                ts = [t for t in tasks if t in set(sub.task)]
                w = 0.8 / len(sets)
                for i, s in enumerate(sets):
                    x = sub[sub.setting == s].set_index("task")
                    ax.bar(np.arange(len(ts)) + i * w - 0.4 + w / 2, [100 * x["diff"].get(t, np.nan) for t in ts], w,
                           yerr=[200 * x.paired_se.get(t, np.nan) for t in ts], color=SERIES[i], label=s.split("+", 1)[1],
                           error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
                ax.axhline(0, color=INK2, lw=0.8)
                ax.set_xticks(range(len(ts)))
                ax.set_xticklabels([t.replace("arc_", "ARC-").replace("_", " ") for t in ts], fontsize=8)
                ax.set_ylabel("Δ score vs. base (points)")
                ax.legend(fontsize=7.5)
                ax.set_title(f"after − before, base = {base}\n(mean of 2 seeds, error bars = ±2 paired SE)", loc="left", fontsize=9.5)
            fig.tight_layout()
            fig.savefig(Path(args.figdir) / f"{args.prefix}_tax.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        print(f"[bench_table] figures -> {args.figdir}")


if __name__ == "__main__":
    main()
