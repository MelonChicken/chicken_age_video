#!/usr/bin/env python3
"""Build E1 (position-only) and E2 (geometry-only) features for RQ2 anchors.

For each anchor, look up the same track's bbox at offsets [-10, -5, 0, 5, 10]
frames (nearest available clean row within 15 frames; otherwise edge-replicate
the anchor bbox) and encode:

  E1 position-only: per frame (cx/W, cy/H) + consecutive-frame deltas -> 18 dims
  E2 geometry-only: per frame (w/W, h/H, w/h, area/(W*H)) + w/h deltas -> 28 dims

Outputs (analysis/):
  - rq2_tabular_features.npz  (X_e1, X_e2, y, anchor_id)
  - rq2_tabular_feature_meta.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "primary_subset.json"
RQ2_CONFIG = ROOT / "configs" / "rq2_config.json"
CORE = ["Eat", "Drink", "Inactive", "Locomotion", "Explor_Forag", "Preening"]


def probe_video_frames(path: Path) -> int:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout.strip().split(",")[0]
    return int(out)


def nearest_indices(frames: np.ndarray, targets: np.ndarray, max_gap: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Nearest row index for each target; also return abs gap."""
    pos = np.searchsorted(frames, targets)
    pos0 = np.clip(pos - 1, 0, len(frames) - 1)
    pos1 = np.clip(pos, 0, len(frames) - 1)
    d0 = np.abs(frames[pos0] - targets)
    d1 = np.abs(frames[pos1] - targets)
    choose1 = d1 < d0
    idx = np.where(choose1, pos1, pos0)
    gap = np.where(choose1, d1, d0)
    return idx, gap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "big-broiler")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--rq2-config", type=Path, default=RQ2_CONFIG)
    parser.add_argument("--anchors", type=Path, default=ROOT / "analysis" / "rq2_anchors.parquet")
    parser.add_argument("--quality-ranges", type=Path, default=ROOT / "analysis" / "video_quality_bad_ranges.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.rq2_config, "r", encoding="utf-8") as f:
        rq2 = json.load(f)
    offsets = np.array(rq2["anchor"]["window_offsets_frames"], dtype=int)
    anchors = pd.read_parquet(args.anchors)
    stems = [s for age in sorted(cfg["stems_by_age"], key=int) for s in cfg["stems_by_age"][age]]

    bad_by_stem: dict[str, list[tuple[int, int]]] = {}
    if args.quality_ranges.exists():
        q = pd.read_csv(args.quality_ranges)
        for _, r in q.iterrows():
            bad_by_stem.setdefault(str(r["stem"]), []).append((int(r["start_frame"]), int(r["end_frame"])))

    # anchors are in file order; process in that order and fill arrays
    n = len(anchors)
    x_e1 = np.full((n, len(offsets) * 2 + (len(offsets) - 1) * 2), np.nan, dtype=np.float32)
    x_e2 = np.full((n, len(offsets) * 4 + (len(offsets) - 1) * 2), np.nan, dtype=np.float32)
    anchor_to_row = {int(aid): i for i, aid in enumerate(anchors["anchor_id"].to_numpy())}
    gap_stats = []

    for stem in stems:
        width = int(stem.split("_")[3])
        height = 1520 if width == 2688 else 1080
        df = pd.read_csv(
            args.data_root / "annotations" / f"{stem}.csv",
            usecols=["frame", "track", "x1", "y1", "x2", "y2"],
            low_memory=False,
        )
        df["frame"] = df["frame"].astype(np.int64)
        df["track"] = df["track"].astype(np.int64)
        bad = np.zeros(len(df), dtype=bool)
        for a, b in bad_by_stem.get(stem, []):
            bad |= (df["frame"].to_numpy() >= a) & (df["frame"].to_numpy() <= b)
        video_frames = probe_video_frames(args.data_root / "videos" / f"{stem}.mp4")
        n_beyond = int((df["frame"].to_numpy() >= video_frames).sum())
        if n_beyond:
            print(f"{stem}: excluding {n_beyond} annotation rows at/after video end ({video_frames} frames)", flush=True)
            bad |= df["frame"].to_numpy() >= video_frames
        df = df.loc[~bad].sort_values(["track", "frame"], kind="stable")
        anchors_stem = anchors[anchors["stem"] == stem]
        track_groups = {int(t): g for t, g in df.groupby("track", sort=False)}
        for _, a in anchors_stem.iterrows():
            row_i = anchor_to_row[int(a["anchor_id"])]
            track = int(a["track"])
            g = track_groups.get(track)
            if g is None or len(g) == 0:
                # should not happen; leave NaN
                continue
            frames = g["frame"].to_numpy()
            x1 = g["x1"].to_numpy(dtype=float)
            y1 = g["y1"].to_numpy(dtype=float)
            x2 = g["x2"].to_numpy(dtype=float)
            y2 = g["y2"].to_numpy(dtype=float)
            targets = int(a["anchor_frame"]) + offsets
            idx, gap = nearest_indices(frames, targets, max_gap=15)
            # cap gap: if nearest is too far, use anchor frame row
            anchor_local = int(np.searchsorted(frames, int(a["anchor_frame"])))
            anchor_local = min(max(anchor_local, 0), len(frames) - 1)
            use_anchor = gap > 15
            idx = np.where(use_anchor, anchor_local, idx)
            gap_stats.append(float(gap.max()))
            bx1, by1, bx2, by2 = x1[idx], y1[idx], x2[idx], y2[idx]
            cx = (bx1 + bx2) / 2.0
            cy = (by1 + by2) / 2.0
            w_px = (bx2 - bx1) * width
            h_px = (by2 - by1) * height
            w_norm = (bx2 - bx1)
            h_norm = (by2 - by1)
            aspect = w_px / np.maximum(h_px, 1e-6)
            area_frac = w_norm * h_norm
            # E1: 5*(cx,cy) + 4*(dx,dy)
            e1_pos = np.stack([cx, cy], axis=1).reshape(-1)
            dxy = np.diff(np.stack([cx, cy], axis=1), axis=0).reshape(-1)
            x_e1[row_i] = np.concatenate([e1_pos, dxy]).astype(np.float32)
            # E2: 5*(w_norm,h_norm,aspect,area_frac) + 4*(dw,dh)
            e2_shape = np.stack([w_norm, h_norm, aspect, area_frac], axis=1).reshape(-1)
            dwh = np.diff(np.stack([w_norm, h_norm], axis=1), axis=0).reshape(-1)
            x_e2[row_i] = np.concatenate([e2_shape, dwh]).astype(np.float32)
        print("features", stem, flush=True)

    if np.isnan(x_e1).any() or np.isnan(x_e2).any():
        raise RuntimeError("NaN in tabular features")
    y = anchors["label_code"].to_numpy(dtype=np.int8)
    anchor_id = anchors["anchor_id"].to_numpy(dtype=np.int64)
    np.savez_compressed(
        args.out_dir / "rq2_tabular_features.npz",
        X_e1=x_e1, X_e2=x_e2, y=y, anchor_id=anchor_id,
    )
    meta = {
        "n_anchors": int(n),
        "offsets_frames": offsets.tolist(),
        "E1_dim": int(x_e1.shape[1]),
        "E2_dim": int(x_e2.shape[1]),
        "E1_layout": "5x(cx/W,cy/H) + 4x(dcx,dcy)",
        "E2_layout": "5x(w/W,h/H,w/h,area_frac) + 4x(dw,dh)",
        "max_nearest_gap_frames_median": float(np.median(gap_stats)),
        "max_nearest_gap_frames_p99": float(np.quantile(gap_stats, 0.99)),
        "max_nearest_gap_frames_max": float(np.max(gap_stats)),
        "note": "Row order matches rq2_anchors.parquet anchor_id ordering.",
    }
    (args.out_dir / "rq2_tabular_feature_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)
    print(f"Wrote {args.out_dir / 'rq2_tabular_features.npz'} shapes E1={x_e1.shape} E2={x_e2.shape}")


if __name__ == "__main__":
    main()
