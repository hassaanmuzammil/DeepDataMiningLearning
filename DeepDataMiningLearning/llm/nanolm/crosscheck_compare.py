"""Compare our `mc_accuracy` with lm_eval question by question, and count char- vs. token-normalization flips.

    python -m nanolm.crosscheck_compare outputs/nanolm/crosscheck/SmolLM2-360M [more dirs] --out <md>

Each directory holds `ours.jsonl` (from `benchmarks crosscheck --dump`) and `lm_eval/` (an lm_eval run of
arc_easy with --log_samples on the same questions). Reports, per model:
  * acc / acc_norm from both scorers and how many predictions differ;
  * the largest per-choice log-likelihood difference (the two must score the same tokens);
  * acc_norm with per-TOKEN normalization, how many predictions flip relative to per-character
    normalization, how many flips are right->wrong / wrong->right, and why: for a flip the two
    normalizations rank two choices differently only when their characters-per-token ratios differ, so
    we report the characters per token of the choice each rule picked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_lm_eval(d: Path) -> dict[int, dict]:
    f = sorted(d.rglob("samples_arc_easy_*.jsonl"))
    if not f:
        raise SystemExit(f"no samples_arc_easy_*.jsonl under {d} (run lm_eval with --log_samples)")
    out = {}
    for line in f[-1].read_text().splitlines():
        s = json.loads(line)
        ll = [float(r[0][0]) if isinstance(r[0], list) else float(r[0]) for r in s["resps"]]
        out[int(s["doc_id"])] = {"loglik": ll, "acc": s["acc"], "acc_norm": s["acc_norm"], "target": s["target"]}
    return out


def compare(d: Path) -> dict:
    ours = [json.loads(l) for l in (d / "ours.jsonl").read_text().splitlines()]
    lm = load_lm_eval(d / "lm_eval")
    n = len(ours)
    diff_pred = diff_pred_n = 0
    max_ll = 0.0
    acc_lm = np.mean([lm[i]["acc"] for i in range(n)])
    accn_lm = np.mean([lm[i]["acc_norm"] for i in range(n)])
    flips = {"total": 0, "right_to_wrong": 0, "wrong_to_right": 0, "wrong_to_wrong": 0}
    cpt_char_pick, cpt_tok_pick, examples = [], [], []
    for r in ours:
        i = r["doc_id"]
        a = np.array(r["loglik"])
        b = np.array(lm[i]["loglik"])
        max_ll = max(max_ll, float(np.abs(a - b).max()))
        # lm_eval's predictions recomputed from its own logged log-likelihoods
        p_lm = int(np.argmax(b))
        p_lm_n = int(np.argmax(b / np.array(r["n_chars"])))
        diff_pred += int(p_lm != r["pred"])
        diff_pred_n += int(p_lm_n != r["pred_norm"])
        if r["pred_norm"] != r["pred_norm_tok"]:
            flips["total"] += 1
            c_ok, t_ok = r["pred_norm"] == r["label"], r["pred_norm_tok"] == r["label"]
            flips["right_to_wrong" if c_ok else ("wrong_to_right" if t_ok else "wrong_to_wrong")] += 1
            cpt = np.array(r["n_chars"]) / np.array(r["n_tokens"])
            cpt_char_pick.append(cpt[r["pred_norm"]])
            cpt_tok_pick.append(cpt[r["pred_norm_tok"]])
            if len(examples) < 3:
                examples.append({"doc_id": i, "n_chars": r["n_chars"], "n_tokens": r["n_tokens"],
                                 "loglik": [round(x, 2) for x in r["loglik"]], "label": r["label"],
                                 "pred_char": r["pred_norm"], "pred_tok": r["pred_norm_tok"]})
    acc = np.mean([r["pred"] == r["label"] for r in ours])
    accn = np.mean([r["pred_norm"] == r["label"] for r in ours])
    acct = np.mean([r["pred_norm_tok"] == r["label"] for r in ours])
    all_cpt = np.concatenate([np.array(r["n_chars"]) / np.array(r["n_tokens"]) for r in ours])
    return {"model": d.name, "n": n, "acc_lm_eval": acc_lm, "acc_ours": acc, "acc_norm_lm_eval": accn_lm,
            "acc_norm_ours": accn, "pred_diff_acc": diff_pred, "pred_diff_acc_norm": diff_pred_n,
            "max_abs_loglik_diff": max_ll, "acc_norm_tok": acct, **{f"flip_{k}": v for k, v in flips.items()},
            "chars_per_tok_all": float(all_cpt.mean()),
            "chars_per_tok_char_pick": float(np.mean(cpt_char_pick)) if cpt_char_pick else float("nan"),
            "chars_per_tok_tok_pick": float(np.mean(cpt_tok_pick)) if cpt_tok_pick else float("nan"),
            "examples": examples}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    res = [compare(Path(d)) for d in args.dirs]
    se = lambda p, n: (p * (1 - p) / n) ** 0.5
    L = ["| model | n | acc lm_eval | acc ours | acc_norm lm_eval | acc_norm ours | predictions that differ (acc / acc_norm) | max abs log-lik diff |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res:
        L.append(f"| {r['model']} | {r['n']} | {r['acc_lm_eval']:.4f} | {r['acc_ours']:.4f} | {r['acc_norm_lm_eval']:.4f} | "
                 f"{r['acc_norm_ours']:.4f} | {r['pred_diff_acc']} / {r['pred_diff_acc_norm']} | {r['max_abs_loglik_diff']:.2e} |")
    L += ["", "| model | acc_norm (chars) | acc_norm (tokens) | Δ | flips | right→wrong | wrong→right | wrong→wrong | chars/token: all choices | chosen by char rule | chosen by token rule |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res:
        L.append(f"| {r['model']} | {r['acc_norm_ours']:.4f} ± {se(r['acc_norm_ours'], r['n']):.3f} | {r['acc_norm_tok']:.4f} | "
                 f"{r['acc_norm_tok'] - r['acc_norm_ours']:+.4f} | {r['flip_total']} ({100 * r['flip_total'] / r['n']:.1f}%) | "
                 f"{r['flip_right_to_wrong']} | {r['flip_wrong_to_right']} | {r['flip_wrong_to_wrong']} | {r['chars_per_tok_all']:.2f} | "
                 f"{r['chars_per_tok_char_pick']:.2f} | {r['chars_per_tok_tok_pick']:.2f} |")
    txt = "\n".join(L)
    print(txt)
    for r in res:
        print(r["model"], "flip examples:", json.dumps(r["examples"]))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n")
        Path(args.out).with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
