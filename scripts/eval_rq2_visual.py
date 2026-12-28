#!/usr/bin/env python3
"""Evaluate RQ2 visual cues E3-E8 (frozen ResNet-18 features + linear probe).

Cues:
  E3 context-only  : expanded 3x crop, focal bbox masked black, frame-mean PCA128
  E4 tight crop    : 1.2x crop, frame-mean PCA128
  E5 expanded crop : 3x crop, frame-mean PCA128
  E6 optical flow  : flow pairs (4), frame-mean PCA128
  E7 RGB video     : E5 PCA128 frame sequence concatenated in order (5 x 128)
  E8 shuffled      : same as E7 but frame order randomly shuffled per anchor

PCA (128 comps) is fit on training-fold frames only (unsupervised, no labels).
Probe: StandardScaler + multinomial LogisticRegression(class_weight='balanced').

Outputs (analysis/):
  - rq2_visual_metrics_by_fold.csv
  - rq2_visual_summary.csv
  - rq2_visual_predictions.parquet
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FOLDS_PATH = ROOT / "configs" / "video_disjoint_folds.json"
RQ2_CONFIG = ROOT / "configs" / "rq2_config.json"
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


def fit_eval_probe(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, C: float, seed: int):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=1500,
            solver="lbfgs",
            random_state=seed,
        ),
    )
    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)
    classes = [int(c) for c in clf.named_steps["logisticregression"].classes_]
    pred = np.array(classes, dtype=int)[proba.argmax(axis=1)]
    return pred, proba, classes


def pca_fit_transform(X_frames: np.ndarray, n_components: int, seed: int):
    """X_frames: [n, T, 512] float16 -> pca object."""
    n, T, D = X_frames.shape
    flat = X_frames.reshape(n * T, D).astype(np.float32, copy=False)
    n_comp = min(n_components, flat.shape[0], D)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    pca.fit(flat)
    return pca


def transform_frames(pca: PCA, X_frames: np.ndarray) -> np.ndarray:
    n, T, D = X_frames.shape
    flat = X_frames.reshape(n * T, D).astype(np.float32, copy=False)
    z = pca.transform(flat).astype(np.float32)
    return z.reshape(n, T, z.shape[1])


def shuffled_concat(tf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n, T, d = tf.shape
    order = np.argsort(rng.random((n, T)), axis=1)
    return np.take_along_axis(tf, order[:, :, None], axis=1).reshape(n, T * d)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--rq2-config", type=Path, default=RQ2_CONFIG)
    parser.add_argument("--anchors", type=Path, default=ROOT / "analysis" / "rq2_anchors.parquet")
    parser.add_argument("--features", type=Path, default=ROOT / "analysis" / "rq2_visual_features.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--pca-components", type=int, default=128)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    with open(args.folds, "r", encoding="utf-8") as f:
        folds = json.load(f)
    anchors = pd.read_parquet(args.anchors)
    feats = np.load(args.features)
    y = anchors["label_code"].to_numpy(dtype=int)
    n = len(anchors)
    base_cues = {"E3": feats["E3"].astype(np.float16), "E4": feats["E4"].astype(np.float16),
                 "E5": feats["E5"].astype(np.float16), "E6": feats["E6"].astype(np.float16)}

    fold_rows = []
    pred_rows = []

    def record_predictions(cue, protocol, train_age, test_age, mask, pred, proba, classes):
        sub = anchors.loc[mask, ["anchor_id", "stem", "age", "track", "anchor_frame"]].copy()
        sub["cue"] = cue
        sub["protocol"] = protocol
        sub["train_age"] = train_age
        sub["test_age"] = test_age
        sub["y_true"] = y[mask]
        sub["y_pred"] = pred
        for c in range(7):
            sub[f"prob_{c}"] = proba[:, classes.index(c)] if c in classes else np.nan
        pred_rows.append(sub)

    def run_models_for_split(protocol, train_age, test_age, tr, te, fold_id, train_videos, test_videos, rng_base, cue_filter_groups):
        """Fit PCA per cue on tr, evaluate mean cues + E7/E8 for E5 sequence."""
        seq_train = seq_test = None
        for cue in ["E3", "E4", "E5", "E6"]:
            t0 = time.time()
            X = base_cues[cue]
            pca = pca_fit_transform(X[tr], args.pca_components, args.seed)
            tr_f = transform_frames(pca, X[tr])
            te_f = transform_frames(pca, X[te])
            Xtr = tr_f.mean(axis=1)
            Xte = te_f.mean(axis=1)
            if cue == "E5":
                seq_train, seq_test = tr_f, te_f
            pred, proba, classes = fit_eval_probe(Xtr, y[tr], Xte, y[te], args.C, args.seed)
            m = compute_metrics(y[te], pred, proba, classes)
            m.update({
                "cue": cue, "protocol": protocol, "age": test_age if protocol == "within_age_lovo" else np.nan,
                "train_age": train_age, "test_age": test_age, "fold": fold_id,
                "train_videos": train_videos, "test_videos": test_videos,
                "n_train": int(tr.sum()), "pca_explained_var": float(pca.explained_variance_ratio_.sum()),
            })
            fold_rows.append(m)
            record_predictions(cue, protocol, train_age, test_age, te, pred, proba, classes)
            print(f"  {protocol} {train_age}->{test_age} fold={fold_id} {cue} f1={m['macro_f1_6class']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if seq_train is not None and cue_filter_groups:
            T, d = seq_train.shape[1], seq_train.shape[2]
            for cue in ["E7", "E8"]:
                t0 = time.time()
                if cue == "E7":
                    Xtr = seq_train.reshape(len(seq_train), T * d)
                    Xte = seq_test.reshape(len(seq_test), T * d)
                else:
                    rng = np.random.default_rng(args.seed + fold_id * 100 + 7)
                    Xtr = shuffled_concat(seq_train, rng)
                    Xte = shuffled_concat(seq_test, rng)
                pred, proba, classes = fit_eval_probe(Xtr, y[tr], Xte, y[te], args.C, args.seed)
                m = compute_metrics(y[te], pred, proba, classes)
                m.update({
                    "cue": cue, "protocol": protocol, "age": test_age if protocol == "within_age_lovo" else np.nan,
                    "train_age": train_age, "test_age": test_age, "fold": fold_id,
                    "train_videos": train_videos, "test_videos": test_videos,
                    "n_train": int(tr.sum()), "pca_explained_var": np.nan,
                })
                fold_rows.append(m)
                record_predictions(cue, protocol, train_age, test_age, te, pred, proba, classes)
                print(f"  {protocol} {train_age}->{test_age} fold={fold_id} {cue} f1={m['macro_f1_6class']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    # within-age LOVO (12 folds)
    for fold in folds["within_age_lovo"]:
        age = int(fold["age"])
        tr = anchors["stem"].isin(set(fold["train_videos"])).to_numpy()
        te = anchors["stem"].isin(set(fold["test_videos"])).to_numpy()
        run_models_for_split(
            "within_age_lovo", age, age, tr, te, int(fold["fold"]),
            ";".join(fold["train_videos"]), ";".join(fold["test_videos"]),
            args.seed, True,
        )

    # cross-age: fit once per train age, evaluate both target ages
    for train_age in [10, 17, 24]:
        fold_entries = [f for f in folds["cross_age"] if int(f["train_age"]) == train_age]
        if not fold_entries:
            continue
        train_stems = set(fold_entries[0]["train_videos"])
        test_ages = [int(f["test_age"]) for f in fold_entries]
        tr = anchors["stem"].isin(train_stems).to_numpy()
        # Fit PCA/model on train age; evaluate each target age separately.
        # To reuse PCA/sequence transforms, compute them once for all non-train rows then split.
        te_any = ~tr
        # Temporarily call a split helper for a combined test, then split metrics. To keep code simple,
        # fit PCA once per cue on train, then run probe per target age.
        seq_train_all = None
        seq_test_all = None
        for cue in ["E3", "E4", "E5", "E6"]:
            X = base_cues[cue]
            pca = pca_fit_transform(X[tr], args.pca_components, args.seed)
            tr_f = transform_frames(pca, X[tr])
            te_f = transform_frames(pca, X[te_any])
            if cue == "E5":
                seq_train_all, seq_test_all = tr_f, te_f
            Xtr = tr_f.mean(axis=1)
            Xte = te_f.mean(axis=1)
            pred_all, proba_all, classes = fit_eval_probe(Xtr, y[tr], Xte, y[te_any], args.C, args.seed)
            # split by target age
            offset = 0
            # need index mapping from te_any rows to age
            te_age_all = anchors.loc[te_any, "age"].to_numpy()
            global_te_idx = np.where(te_any)[0]
            for te_age in test_ages:
                sel = te_age_all == te_age
                local_idx = np.where(sel)[0]
                te_mask = np.zeros(n, dtype=bool)
                te_mask[global_te_idx[local_idx]] = True
                pred = pred_all[local_idx]
                proba = proba_all[local_idx]
                fold = [f for f in fold_entries if int(f["test_age"]) == te_age][0]
                m = compute_metrics(y[te_mask], pred, proba, classes)
                m.update({
                    "cue": cue, "protocol": "cross_age", "age": np.nan,
                    "train_age": train_age, "test_age": te_age,
                    "fold": int(f"{train_age}{te_age}"),
                    "train_videos": ";".join(fold["train_videos"]),
                    "test_videos": ";".join(fold["test_videos"]),
                    "n_train": int(tr.sum()), "pca_explained_var": float(pca.explained_variance_ratio_.sum()),
                })
                fold_rows.append(m)
                record_predictions(cue, "cross_age", train_age, te_age, te_mask, pred, proba, classes)
                print(f"  cross_age {train_age}->{te_age} {cue} f1={m['macro_f1_6class']:.3f}", flush=True)
        # E7/E8 for cross-age: fit once train, evaluate each target age
        if seq_train_all is not None:
            T, d = seq_train_all.shape[1], seq_train_all.shape[2]
            te_age_all = anchors.loc[te_any, "age"].to_numpy()
            global_te_idx = np.where(te_any)[0]
            for cue in ["E7", "E8"]:
                if cue == "E7":
                    Xtr = seq_train_all.reshape(len(seq_train_all), T * d)
                    Xte = seq_test_all.reshape(len(seq_test_all), T * d)
                else:
                    rng = np.random.default_rng(args.seed + 900 + train_age)
                    Xtr = shuffled_concat(seq_train_all, rng)
                    Xte = shuffled_concat(seq_test_all, rng)
                pred_all, proba_all, classes = fit_eval_probe(Xtr, y[tr], Xte, y[te_any], args.C, args.seed)
                for te_age in test_ages:
                    local_idx = np.where(te_age_all == te_age)[0]
                    te_mask = np.zeros(n, dtype=bool)
                    te_mask[global_te_idx[local_idx]] = True
                    pred = pred_all[local_idx]
                    proba = proba_all[local_idx]
                    fold = [f for f in fold_entries if int(f["test_age"]) == te_age][0]
                    m = compute_metrics(y[te_mask], pred, proba, classes)
                    m.update({
                        "cue": cue, "protocol": "cross_age", "age": np.nan,
                        "train_age": train_age, "test_age": te_age,
                        "fold": int(f"{train_age}{te_age}"),
                        "train_videos": ";".join(fold["train_videos"]),
                        "test_videos": ";".join(fold["test_videos"]),
                        "n_train": int(tr.sum()), "pca_explained_var": np.nan,
                    })
                    fold_rows.append(m)
                    record_predictions(cue, "cross_age", train_age, te_age, te_mask, pred, proba, classes)
                    print(f"  cross_age {train_age}->{te_age} {cue} f1={m['macro_f1_6class']:.3f}", flush=True)

    metrics = pd.DataFrame(fold_rows)
    metrics.to_csv(args.out_dir / "rq2_visual_metrics_by_fold.csv", index=False)
    preds = pd.concat(pred_rows, ignore_index=True)
    preds.to_parquet(args.out_dir / "rq2_visual_predictions.parquet", index=False)

    metric_cols = [
        "macro_f1_6class", "balanced_accuracy_6class", "accuracy_7class",
        "eat_auprc", "drink_auprc", "eat_f1", "drink_f1",
    ]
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
    summary.to_csv(args.out_dir / "rq2_visual_summary.csv", index=False)
    print("\nVisual within-age LOVO summary:")
    show = ["cue", "group", "macro_f1_6class_mean", "balanced_accuracy_6class_mean", "accuracy_7class_mean", "eat_auprc_mean", "drink_auprc_mean"]
    print(summary[(summary["protocol"] == "within_age_lovo") & (summary["group"] != "all_ages")][show].round(3).to_string(index=False))
    print(f"\nWrote {args.out_dir / 'rq2_visual_metrics_by_fold.csv'}")


if __name__ == "__main__":
    main()
