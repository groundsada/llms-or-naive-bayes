"""
Statistical significance tests between two classifiers' per-sample predictions.

Consumes the `<dataset>_preds.json` files written by run_benchmark.py
(schema: {"y_true": [...], "models": {name: [pred, ...]}, ...}) and reports,
for every model pair on the SAME samples:
  - McNemar's test (exact binomial for small discordant counts, chi-sq w/ continuity
    correction otherwise) on the paired correct/incorrect outcomes.
  - Paired bootstrap CI on the accuracy difference (model_a - model_b).

A difference is only "significant" if McNemar p < alpha AND the bootstrap CI on the
accuracy gap excludes 0. This is what Phase 8 uses to gate "beats/exceeds" claims (8.1).

Usage:
    python -m src.eval.significance results/ag_news_preds.json
    python -m src.eval.significance results/ag_news_preds.json --a ComplementNB --b qwen3.6-27b-zeroshot
"""
import argparse
import json
import sys
from itertools import combinations

import numpy as np
from scipy import stats


def mcnemar(correct_a, correct_b):
    """McNemar on paired boolean correctness arrays. Returns (statistic, p, b, c)."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum(a & ~b))   # a right, b wrong
    n10 = int(np.sum(~a & b))   # a wrong, b right
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0, n01, n10
    if n < 25:
        # Exact binomial (two-sided) — appropriate for small discordant counts.
        p = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)
        stat = float(min(n01, n10))
    else:
        # Chi-square with continuity correction.
        stat = (abs(n01 - n10) - 1.0) ** 2 / n
        p = float(stats.chi2.sf(stat, 1))
    return stat, p, n01, n10


def paired_bootstrap_acc_diff(correct_a, correct_b, n_boot=10000, alpha=0.05, seed=42):
    """Bootstrap CI on accuracy(a) - accuracy(b) over the same paired samples."""
    rng = np.random.default_rng(seed)
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def compare(y_true, pred_a, pred_b, name_a="A", name_b="B", alpha=0.05):
    yt = [str(y) for y in y_true]
    ca = [str(p) == t for p, t in zip(pred_a, yt)]
    cb = [str(p) == t for p, t in zip(pred_b, yt)]
    stat, p, n01, n10 = mcnemar(ca, cb)
    diff, lo, hi = paired_bootstrap_acc_diff(ca, cb, alpha=alpha)
    ci_excludes_0 = (lo > 0) or (hi < 0)
    significant = (p < alpha) and ci_excludes_0
    return {
        "model_a": name_a, "model_b": name_b,
        "acc_a": float(np.mean(ca)), "acc_b": float(np.mean(cb)),
        "acc_diff_a_minus_b": diff,
        "bootstrap_ci": [lo, hi],
        "mcnemar_stat": stat, "mcnemar_p": p,
        "discordant_a_right_b_wrong": n01, "discordant_b_right_a_wrong": n10,
        "significant": bool(significant),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds_json", help="Path to <dataset>_preds.json")
    ap.add_argument("--a", help="Model name A (default: all pairs)")
    ap.add_argument("--b", help="Model name B")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", help="Optional path to write the comparison JSON")
    args = ap.parse_args()

    with open(args.preds_json) as f:
        data = json.load(f)
    y_true = data["y_true"]
    models = data["models"]

    if args.a and args.b:
        pairs = [(args.a, args.b)]
    else:
        pairs = list(combinations(models.keys(), 2))

    out = []
    for na, nb in pairs:
        if na not in models or nb not in models:
            print(f"  skip {na} vs {nb}: missing", file=sys.stderr)
            continue
        res = compare(y_true, models[na], models[nb], na, nb, alpha=args.alpha)
        out.append(res)
        flag = "***" if res["significant"] else "ns "
        print(f"{flag} {na:>28} vs {nb:<28} "
              f"Δacc={res['acc_diff_a_minus_b']:+.4f} "
              f"CI[{res['bootstrap_ci'][0]:+.4f},{res['bootstrap_ci'][1]:+.4f}] "
              f"McNemar p={res['mcnemar_p']:.4g}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved comparisons to {args.out}")


if __name__ == "__main__":
    main()
