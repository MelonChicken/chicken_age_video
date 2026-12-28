#!/usr/bin/env python3
"""Merge RQ2 tabular and visual fold metrics into unified tables and cue gains.

Inputs (analysis/):
  - rq2_tabular_metrics_by_fold.csv
  - rq2_visual_metrics_by_fold.csv (if present)

Outputs (analysis/):
  - rq2_metrics_by_fold.csv
  - rq2_metrics_by_age_cue.csv
  - rq2_summary.csv
  - rq2_cue_gains_by_fold.csv
  - rq2_cue_gain_age_contrasts.csv (10 vs 24 within-age LOVO)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRIC_COLS = [
    "macro_f1_6class", "balanced_accuracy_6class", "accuracy_7class",
    "macro_f1_7class", "eat_auprc", "drink_auprc", "eat_f1", "drink_f1",
]
GAIN_PAIRS = [
    ("E7-E8", "E7", "E8"),
    ("E5-E4", "E5", "E4"),
    ("E5-E3", "E5", "E3"),
    ("E5-E1", "E5", "E1"),
    ("E5-E2", "E5", "E2"),
    ("E4-E1", "E4", "E1"),
    ("E3-E1", "E3", "E1"),
    ("E4-E2", "E4", "E2"),
    ("E3-E2", "E3", "E2"),
    ("E7-E5", "E7", "E5"),
]


def boot_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    ia = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    ib = b[rng.integers(0, len(b), size=(n_boot, len(b)))].mean(axis=1)
    d = ib - ia
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()
    out = args.out_dir
    frames = []
    for name in ["rq2_tabular_metrics_by_fold.csv", "rq2_visual_metrics_by_fold.csv"]:
        p = out / name
        if p.exists():
            d = pd.read_csv(p)
            frames.append(d)
            print("loaded", name, d.shape)
    if not frames:
        raise SystemExit("No metrics files found")
    metrics = pd.concat(frames, ignore_index=True)
    # ensure consistent dtypes/cols
    metrics.to_csv(out / "rq2_metrics_by_fold.csv", index=False)

    # age x cue table (within-age LOVO)
    rng_ci = np.random.default_rng(args.seed)
    lovo = metrics[metrics["protocol"] == "within_age_lovo"].copy()
    rows = []
    for (cue, age), g in lovo.groupby(["cue", "age"]):
        r = {"cue": cue, "age": int(age), "n_folds": len(g)}
        for c in METRIC_COLS:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1))
            vals = g[c].to_numpy(dtype=float)
            if len(vals) > 1:
                bm = vals[rng_ci.integers(0, len(vals), size=(args.n_boot, len(vals)))].mean(axis=1)
                r[f"{c}_ci_lo"] = float(np.quantile(bm, 0.025))
                r[f"{c}_ci_hi"] = float(np.quantile(bm, 0.975))
            else:
                r[f"{c}_ci_lo"] = np.nan
                r[f"{c}_ci_hi"] = np.nan
        rows.append(r)
    by_age_cue = pd.DataFrame(rows).sort_values(["age", "cue"]).reset_index(drop=True)
    by_age_cue.to_csv(out / "rq2_metrics_by_age_cue.csv", index=False)

    # full summary
    srows = []
    for (cue, age), g in lovo.groupby(["cue", "age"]):
        r = {"cue": cue, "protocol": "within_age_lovo", "group": f"age_{int(age)}", "n_folds": len(g)}
        for c in METRIC_COLS:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1))
        srows.append(r)
    for cue, g in lovo.groupby("cue"):
        r = {"cue": cue, "protocol": "within_age_lovo", "group": "all_ages", "n_folds": len(g)}
        for c in METRIC_COLS:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1))
        srows.append(r)
    cross = metrics[metrics["protocol"] == "cross_age"]
    for (cue, train_age, test_age), g in cross.groupby(["cue", "train_age", "test_age"]):
        r = {"cue": cue, "protocol": "cross_age", "group": f"{int(train_age)}->{int(test_age)}", "n_folds": len(g)}
        for c in METRIC_COLS:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1))
        srows.append(r)
    summary = pd.DataFrame(srows)
    summary.to_csv(out / "rq2_summary.csv", index=False)

    # paired cue gains per fold (within-age LOVO + cross-age)
    # LOVO fold uniquely maps to test video; use (protocol, age, fold, test_videos) as key.
    keys = ["protocol", "age", "fold", "test_videos", "train_age", "test_age"]
    # some columns may have NaN age for cross_age; group keys with dropna=False
    long_rows = []
    for (protocol, age, train_age, test_age, fold, test_videos), g in metrics.groupby(
        ["protocol", "age", "train_age", "test_age", "fold", "test_videos"], dropna=False
    ):
        gmap = {r["cue"]: r for _, r in g.iterrows()}
        for gname, ca, cb in GAIN_PAIRS:
            if ca not in gmap or cb not in gmap:
                continue
            for c in METRIC_COLS:
                long_rows.append(
                    {
                        "protocol": protocol,
                        "age": age,
                        "train_age": train_age,
                        "test_age": test_age,
                        "fold": fold,
                        "test_videos": test_videos,
                        "gain_name": gname,
                        "cue_a": ca,
                        "cue_b": cb,
                        "metric": c,
                        "value_a": float(gmap[ca][c]),
                        "value_b": float(gmap[cb][c]),
                        # gain_name "A-B" always means cue A minus cue B
                        "gain": float(gmap[ca][c] - gmap[cb][c]),
                    }
                )
    gain_cols = [
        "protocol", "age", "train_age", "test_age", "fold", "test_videos",
        "gain_name", "cue_a", "cue_b", "metric", "value_a", "value_b", "gain",
    ]
    gains = pd.DataFrame(long_rows, columns=gain_cols)
    gains.to_csv(out / "rq2_cue_gains_by_fold.csv", index=False)

    # age contrasts 10 vs 24 on LOVO gains
    rng = np.random.default_rng(args.seed)
    lovo_g = gains[gains["protocol"] == "within_age_lovo"]
    crows = []
    for (gname, c), gg in lovo_g.groupby(["gain_name", "metric"]):
        a = gg[gg["age"] == 10].sort_values("fold")["gain"].to_numpy()
        b = gg[gg["age"] == 24].sort_values("fold")["gain"].to_numpy()
        if len(a) == 0 or len(b) == 0:
            continue
        diff = float(b.mean() - a.mean())
        lo, hi = boot_diff_ci(a, b, args.n_boot, rng)
        # fold-level sign consistency within each age
        sign = 1 if diff > 0 else -1
        n24_pos = int((np.sign(b) == sign).sum())
        n10_pos = int((np.sign(a) == sign).sum())
        n_pairs = len(a) * len(b)
        pair_match = int(sum(np.sign(y - x) == sign for x in a for y in b))
        crows.append(
            {
                "gain_name": gname,
                "metric": c,
                "mean_10": float(a.mean()),
                "sd_10": float(a.std(ddof=1)),
                "mean_24": float(b.mean()),
                "sd_24": float(b.std(ddof=1)),
                "diff_24_minus_10": diff,
                "ci_low": lo,
                "ci_high": hi,
                "fold_same_dir_10_of_4": n10_pos,
                "fold_same_dir_24_of_4": n24_pos,
                "pair_same_dir_of_16": pair_match,
            }
        )
    contrast_cols = [
        "gain_name", "metric", "mean_10", "sd_10", "mean_24", "sd_24",
        "diff_24_minus_10", "ci_low", "ci_high", "fold_same_dir_10_of_4",
        "fold_same_dir_24_of_4", "pair_same_dir_of_16",
    ]
    contrasts = pd.DataFrame(crows, columns=contrast_cols)
    if len(contrasts):
        contrasts = contrasts.sort_values(["metric", "gain_name"]).reset_index(drop=True)
    contrasts.to_csv(out / "rq2_cue_gain_age_contrasts.csv", index=False)

    print("\n== rq2_metrics_by_age_cue (macro_f1_6class) ==")
    print(
        by_age_cue.pivot(index="cue", columns="age", values="macro_f1_6class_mean").round(3).to_string()
        if len(by_age_cue) else "empty"
    )
    print("\n== age contrast of cue gains (macro_f1_6class, 24 minus 10) ==")
    sub = contrasts[contrasts["metric"] == "macro_f1_6class"] if len(contrasts) else contrasts
    if len(sub):
        print(sub[["gain_name", "mean_10", "mean_24", "diff_24_minus_10", "ci_low", "ci_high"]].round(3).to_string(index=False))
    else:
        print("no cue-pair gains available yet")
    print(f"\nWrote unified tables to {out}")


if __name__ == "__main__":
    main()
