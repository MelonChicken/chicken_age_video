"""Frozen RQ2 E5 features, paired ordered/shuffled GRUs. Run after combine_rq2_visual."""
import argparse
import json
from pathlib import Path
from full_dataset import ALL, prepare

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from eval_rq2_visual import (FOLDS_PATH, ROOT, compute_metrics, pca_fit_transform,
                             shuffled_concat, transform_frames)

BASE = 20261228
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA = ROOT / "analysis"
OUT = DATA / "resnet_gru"


def fit_predict(x, y, test, seed, batch_size=None):
    # Identical initial weights and minibatch permutations within each pair.
    torch.manual_seed(seed)
    rnn = nn.GRU(128, 64, batch_first=True).to(DEVICE)
    head = nn.Linear(64, 7).to(DEVICE)
    opt = torch.optim.AdamW([*rnn.parameters(), *head.parameters()], lr=0.001)
    # Full runs stream mini-batches. Preserve the original 12-video protocol.
    storage = "cpu" if batch_size is not None else DEVICE
    target = torch.tensor(y, dtype=torch.long, device=storage)
    counts = torch.bincount(target, minlength=7).to(DEVICE)
    loss = nn.CrossEntropyLoss(weight=counts.clamp_min(1).float().reciprocal())
    x = torch.as_tensor(x, device=storage)
    for _ in range(10):
        for idx in torch.randperm(len(y), device=storage).split(batch_size or 512):
            opt.zero_grad(set_to_none=True)
            logits = head(rnn(x[idx].to(DEVICE))[1][-1])
            loss(logits, target[idx].to(DEVICE)).backward()
            opt.step()
    with torch.no_grad():
        outputs = []
        for batch in torch.as_tensor(test).split(batch_size or len(test)):
            hidden = rnn(batch.to(DEVICE))[1][-1]
            outputs.append(head(hidden).softmax(1).cpu())
        return torch.cat(outputs).numpy()


def evaluate_all(anchors, x, out, batch_size=32):
    """Fit the fixed 10-epoch model on train only and score both held-out sets."""
    train = anchors.split.eq("train").to_numpy()
    held = anchors.loc[~train, ["anchor_id", "stem", "age", "split", "label_code"]]
    y = anchors.label_code.to_numpy(dtype=int)
    if set(y[train]) != set(range(7)) or anchors.groupby("stem").split.nunique().max() != 1:
        raise ValueError("Check training class coverage and split isolation")
    print("Fitting PCA", DEVICE, x.shape, flush=True)
    pca = pca_fit_transform(x[train], 128, BASE)
    a, b = transform_frames(pca, x[train]), transform_frames(pca, x[~train])
    mu, sd = a.mean((0, 1)), a.std((0, 1)).clip(min=1e-6)
    a, b = (a - mu) / sd, (b - mu) / sd
    metrics, predictions = [], []
    for cue in ("ordered", "shuffled"):
        if cue == "shuffled":
            rng = np.random.default_rng(BASE + 7)
            a = shuffled_concat(a, rng).reshape(a.shape)
            b = shuffled_concat(b, rng).reshape(b.shape)
        for seed in range(BASE, BASE + 3):
            prob = fit_predict(a, y[train], b, seed, batch_size)
            pred = prob.argmax(1)
            predictions.append(held.assign(cue=cue, seed=seed, y_pred=pred,
                               **{f"prob_{i}": prob[:, i] for i in range(7)}))
            for split in ("validation", "test"):
                mask = held.split.eq(split).to_numpy()
                scores = compute_metrics(y[~train][mask], pred[mask], prob[mask], list(range(7)))
                metrics.append(dict(split=split, seed=seed, cue=cue, **scores))
            print("Completed", cue, seed, flush=True)
    df = pd.DataFrame(metrics)
    df.to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / "predictions.parquet")
    avg = df.drop(columns="seed").groupby(["split", "cue"]).mean()
    avg.to_csv(out / "summary.csv")
    print(avg.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Prepare and evaluate all 102 videos")
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--check-only", action="store_true", help="Check full dataset without training")
    parser.add_argument("--workers", type=int, default=1, help="Preprocessing processes per GPU")
    parser.add_argument("--batch-size", type=int, default=32, help="Full run: ResNet and GRU batch size (default 32)")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild all102 preprocessing caches")
    args = parser.parse_args()
    if min(args.batch_size, args.workers) < 1:
        parser.error("workers and batch-size must be positive")
    torch.set_num_threads(2)
    if args.all:
        data = prepare(args)
        if data is not None:
            evaluate_all(*data, ALL, args.batch_size)
        return
    if args.check_only or args.rebuild:
        parser.error("--check-only and --rebuild require --all")
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf8"))
    anchors = pd.read_parquet(DATA / "rq2_anchors.parquet")
    with np.load(DATA / "rq2_visual_features.npz") as cache:
        x = cache["E5"]
    if x.shape != (len(anchors), 5, 512) or not np.array_equal(
            anchors.anchor_id, np.arange(len(x))) or not np.isfinite(x).all():
        raise ValueError("Check E5 features and anchor order")
    y = anchors.label_code.to_numpy(dtype=int)
    metrics, predictions = [], []
    OUT.mkdir(exist_ok=True)
    print(DEVICE, x.shape, flush=True)
    for protocol in ("within_age_lovo", "cross_age"):
        for f in folds[protocol]:
            within = protocol == "within_age_lovo"
            age = f["age"] if within else f["train_age"]
            test_age = f["age"] if within else f["test_age"]
            fold = f["fold"] if within else -1
            tr = anchors.stem.isin(f["train_videos"]).to_numpy()
            # Match RQ2's permutation stream across both cross-age target sets.
            te = anchors.stem.isin(f["test_videos"]).to_numpy() if within else ~tr
            keep = anchors.age.to_numpy()[te] == test_age
            if (tr & te).any() or not tr.any() or not keep.any() or set(
                    anchors.loc[te, "stem"][keep]) != set(f["test_videos"]):
                raise ValueError(f)
            pca = pca_fit_transform(x[tr], 128, BASE)
            a, b = transform_frames(pca, x[tr]), transform_frames(pca, x[te])
            mu, sd = a.mean((0, 1)), a.std((0, 1)).clip(min=1e-6)
            a, b = (a - mu) / sd, (b - mu) / sd
            rng = np.random.default_rng(BASE + (100 * fold + 7 if within else 900 + age))
            for cue in ("ordered", "shuffled"):
                if cue == "shuffled":
                    a = shuffled_concat(a, rng).reshape(a.shape)
                    b = shuffled_concat(b, rng).reshape(b.shape)
                for seed in range(BASE, BASE + 3):
                    prob = fit_predict(a, y[tr], b[keep], seed)
                    pred = prob.argmax(1)
                    meta = dict(protocol=protocol, train_age=age, test_age=test_age,
                                fold=fold, seed=seed, cue=cue)
                    m = compute_metrics(y[te][keep], pred, prob, list(range(7)))
                    metrics.append({**meta, **m})
                    rows = anchors.loc[te, ["anchor_id", "stem", "label_code"]].iloc[keep]
                    predictions.append(rows.assign(**meta, y_pred=pred, **{
                        f"prob_{i}": prob[:, i] for i in range(7)}))
            print(protocol, age, test_age, fold, flush=True)
    df = pd.DataFrame(metrics)
    df.to_csv(OUT / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(OUT / "predictions.parquet")
    avg = df.groupby(["protocol", "train_age", "test_age", "cue"])[
        ["macro_f1_6class", "balanced_accuracy_6class", "accuracy_7class"]].mean()
    avg.to_csv(OUT / "summary.csv")
    print(avg.to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
