#!/usr/bin/env python3
"""Evaluate RQ2 E1 (position-only) and E2 (geometry-only) cues.

Protocols:
  - within_age_lovo: 12 folds (4 per age), train 3 videos / test 1 video.
  - cross_age: 6 directions, train all 4 videos of one age / test all 4 of another.

Probe: StandardScaler + multinomial LogisticRegression(class_weight='balanced').
Metrics: 6-class macro-F1, 6-class balanced accuracy (macro recall),
7-class accuracy, Eat/Drink AUPRC, Eat/Drink F1.

Outputs (analysis/):
  - rq2_tabular_metrics_by_fold.csv
  - rq2_tabular_summary.csv
  - rq2_tabular_predictions.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "primary_subset.json"
FOLDS_PATH = ROOT / "configs" / "video_disjoint_folds.json"
CORE = ["Eat", "Drink", "Inactive", "Locomotion", "Explor_Forag", "Preening"]
CORE_CODES = list(range(6))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray, classes: list[int]) -> dict:
    out = {
        "n_test": int(len(y_true)),
        "macro_f1_6class": float(f1_score(y_true, y_pred, labels=CORE_CODES, average="macro", zero_division=0)),
        "balanced_accuracy_6class": float(recall_score(y_true, y_pred, labels=CORE_CODES, average="macro", zero_division=0)),
        "accuracy_7class": float(accuracy_score(y_true, y_pred)),
        "macro_f1_7class": float(f1_score(y_true, y_pred, labels=list(range(7)), average="macro", zero_division=0)),
    }
    col = {c: i for i, c in enumerate(classes)}
    for code, name in [(0, "eat"), (1, "drink")]:
        if code in col and (y_true == code).any():
            p = proba[:, col[code]]
            out[f"{name}_auprc"] = float(average_precision_score((y_true == code).astype(int), p))
            out[f"{name}_f1"] = float(f1_score(y_true, y_pred, labels=[code], average="macro", zero_division=0))
        else:
            out[f"{name}_auprc"] = np.nan
            out[f"{name}_f1"] = np.nan
    return out


def fit_eval(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    C: float = 1.0,
    seed: int = 20261228,
) -> tuple[np.ndarray, np.ndarray, object]:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=seed,
        ),
    )
    clf.fit(X_train, y_train)
    proba_raw = clf.predict_proba(X_test)
    classes = [int(c) for c in clf.named_steps["logisticregression"].classes_]
    pred = np.array(classes, dtype=int)[proba_raw.argmax(axis=1)]
    return pred, proba_raw, classes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--anchors", type=Path, default=ROOT / "analysis" / "rq2_anchors.parquet")
    parser.add_argument("--features", type=Path, default=ROOT / "analysis" / "rq2_tabular_features.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    with open(args.folds, "r", encoding="utf-8") as f:
        folds = json.load(f)
    anchors = pd.read_parquet(args.anchors)
    data = np.load(args.features)
    y = data["y"].astype(int)
    aid = data["anchor_id"].astype(int)
    if not np.array_equal(aid, anchors["anchor_id"].to_numpy()):
        raise RuntimeError("anchor_id order mismatch between anchors and features")
    X_by_cue = {"E1": data["X_e1"], "E2": data["X_e2"]}

    fold_rows = []
    pred_rows = []

    for cue, X in X_by_cue.items():
        # within-age LOVO
        for fold in folds["within_age_lovo"]:
            age = int(fold["age"])
            train_stems = set(fold["train_videos"])
            test_stems = set(fold["test_videos"])
            tr = anchors["stem"].isin(train_stems).to_numpy()
            te = anchors["stem"].isin(test_stems).to_numpy()
            pred, proba, classes = fit_eval(X[tr], y[tr], X[te], y[te], C=args.C, seed=args.seed)
            m = compute_metrics(y[te], pred, proba, classes)
            m.update(
                {
                    "cue": cue,
                    "protocol": "within_age_lovo",
                    "age": age,
                    "train_age": age,
                    "test_age": age,
                    "train_videos": ";".join(fold["train_videos"]),
                    "test_videos": ";".join(fold["test_videos"]),
                    "n_train": int(tr.sum()),
                    "fold": int(fold["fold"]),
                }
            )
            fold_rows.append(m)
            # save predictions
            sub = anchors.loc[te, ["anchor_id", "stem", "age", "track", "anchor_frame"]].copy()
            sub["cue"] = cue
            sub["protocol"] = "within_age_lovo"
            sub["train_age"] = age
            sub["test_age"] = age
            sub["y_true"] = y[te]
            sub["y_pred"] = pred
            for j, c in enumerate(range(7)):
                sub[f"prob_{c}"] = proba[:, classes.index(c)] if c in classes else np.nan
            pred_rows.append(sub)

        # cross-age
        for fold in folds["cross_age"]:
            train_age = int(fold["train_age"])
            test_age = int(fold["test_age"])
            tr = anchors["stem"].isin(set(fold["train_videos"])).to_numpy()
            te = anchors["stem"].isin(set(fold["test_videos"])).to_numpy()
            pred, proba, classes = fit_eval(X[tr], y[tr], X[te], y[te], C=args.C, seed=args.seed)
            m = compute_metrics(y[te], pred, proba, classes)
            m.update(
                {
                    "cue": cue,
                    "protocol": "cross_age",
                    "age": np.nan,
                    "train_age": train_age,
                    "test_age": test_age,
                    "train_videos": ";".join(fold["train_videos"]),
                    "test_videos": ";".join(fold["test_videos"]),
                    "n_train": int(tr.sum()),
                    "fold": int(f"{train_age}{test_age}"),
                }
            )
            fold_rows.append(m)
            sub = anchors.loc[te, ["anchor_id", "stem", "age", "track", "anchor_frame"]].copy()
            sub["cue"] = cue
            sub["protocol"] = "cross_age"
            sub["train_age"] = train_age
            sub["test_age"] = test_age
            sub["y_true"] = y[te]
            sub["y_pred"] = pred
            for c in range(7):
                sub[f"prob_{c}"] = proba[:, classes.index(c)] if c in classes else np.nan
            pred_rows.append(sub)
        print("done", cue, flush=True)

    metrics = pd.DataFrame(fold_rows)
    metrics.to_csv(args.out_dir / "rq2_tabular_metrics_by_fold.csv", index=False)
    preds = pd.concat(pred_rows, ignore_index=True)
    preds.to_parquet(args.out_dir / "rq2_tabular_predictions.parquet", index=False)

    metric_cols = [
        "macro_f1_6class", "balanced_accuracy_6class", "accuracy_7class",
        "eat_auprc", "drink_auprc", "eat_f1", "drink_f1",
    ]
    # summary: per cue x protocol x age (LOVO) / direction (cross-age)
    rows = []
    lovo = metrics[metrics["protocol"] == "within_age_lovo"]
    for (cue, age), g in lovo.groupby(["cue", "age"]):
        r = {"cue": cue, "protocol": "within_age_lovo", "group": f"age_{int(age)}", "n_folds": len(g)}
        for c in metric_cols:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1))
        rows.append(r)
    for cue, g in lovo.groupby("cue"):
        r = {"cue": cue, "protocol": "within_age_lovo", "group": "all_ages", "n_folds": len(g)}
        for c in metric_cols:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1))
        rows.append(r)
    cross = metrics[metrics["protocol"] == "cross_age"]
    for (cue, train_age, test_age), g in cross.groupby(["cue", "train_age", "test_age"]):
        r = {"cue": cue, "protocol": "cross_age", "group": f"{int(train_age)}->{int(test_age)}", "n_folds": len(g)}
        for c in metric_cols:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1))
        rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out_dir / "rq2_tabular_summary.csv", index=False)

    print("\nWithin-age LOVO summary (mean over 4 folds per age):")
    show_cols = ["cue", "group", "macro_f1_6class_mean", "balanced_accuracy_6class_mean", "accuracy_7class_mean", "eat_auprc_mean", "drink_auprc_mean"]
    print(lovo_sum := summary[(summary["protocol"] == "within_age_lovo") & (summary["group"] != "all_ages")][show_cols].round(3).to_string(index=False))
    print("\nCross-age summary:")
    show_cross = ["cue", "group", "macro_f1_6class_mean", "balanced_accuracy_6class_mean", "accuracy_7class_mean"]
    print(summary[summary["protocol"] == "cross_age"][show_cross].round(3).to_string(index=False))
    print(f"\nWrote {args.out_dir / 'rq2_tabular_metrics_by_fold.csv'}")


if __name__ == "__main__":
    main()
