#!/usr/bin/env python3
"""Build RQ2 anchor table: every 125th clean valid row per track (5 s of valid observation).

Quality mask: frames inside analysis/video_quality_bad_ranges.csv are excluded
before anchor selection. Labels: 6 core classes + Other (unknown valid actions).

Output: analysis/rq2_anchors.parquet (+ rq2_anchor_counts.csv)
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
LABEL_TO_CODE = {c: i for i, c in enumerate(CORE)}
LABEL_TO_CODE["Other"] = 6


def probe_video_frames(path: Path) -> int:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout.strip().split(",")[0]
    return int(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "big-broiler")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--rq2-config", type=Path, default=RQ2_CONFIG)
    parser.add_argument("--quality-ranges", type=Path, default=ROOT / "analysis" / "video_quality_bad_ranges.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.rq2_config, "r", encoding="utf-8") as f:
        rq2 = json.load(f)
    stride = int(rq2["anchor"]["valid_row_stride_per_track"])
    ignore = set(rq2["labels"]["ignore_labels"])
    stems = [s for age in sorted(cfg["stems_by_age"], key=int) for s in cfg["stems_by_age"][age]]

    bad_by_stem: dict[str, list[tuple[int, int]]] = {}
    if args.quality_ranges.exists():
        q = pd.read_csv(args.quality_ranges)
        for _, r in q.iterrows():
            bad_by_stem.setdefault(str(r["stem"]), []).append((int(r["start_frame"]), int(r["end_frame"])))

    anchor_frames = []
    for stem in stems:
        age = int(stem.split("_")[2])
        width = int(stem.split("_")[3])
        height = 1520 if width == 2688 else 1080
        df = pd.read_csv(
            args.data_root / "annotations" / f"{stem}.csv",
            usecols=["frame", "track", "x1", "y1", "x2", "y2", "actions_ground"],
            low_memory=False,
        )
        df["frame"] = df["frame"].astype(np.int64)
        df["track"] = df["track"].astype(np.int64)
        df["actions_ground"] = df["actions_ground"].fillna("").astype(str).str.strip()
        bad = np.zeros(len(df), dtype=bool)
        for a, b in bad_by_stem.get(stem, []):
            bad |= (df["frame"].to_numpy() >= a) & (df["frame"].to_numpy() <= b)
        # Annotation rows can reference frame indices that do not exist in the
        # encoded video (e.g. 039 has rows at frame 7445; video ends at 7444).
        video_frames = probe_video_frames(args.data_root / "videos" / f"{stem}.mp4")
        bad |= df["frame"].to_numpy() >= video_frames
        clean = (~df["actions_ground"].isin(ignore).to_numpy()) & (~bad)
        df = df.loc[clean].sort_values(["track", "frame"], kind="stable").reset_index(drop=True)
        for track, g in df.groupby("track", sort=False):
            g = g.sort_values("frame", kind="stable").reset_index(drop=True)
            anchors = g.iloc[::stride]
            if anchors.empty:
                continue
            x1 = anchors["x1"].to_numpy(dtype=float)
            y1 = anchors["y1"].to_numpy(dtype=float)
            x2 = anchors["x2"].to_numpy(dtype=float)
            y2 = anchors["y2"].to_numpy(dtype=float)
            lbl = anchors["actions_ground"].to_numpy()
            label = np.where(np.isin(lbl, CORE), lbl, "Other")
            for i in range(len(anchors)):
                anchor_frames.append(
                    {
                        "stem": stem,
                        "age": age,
                        "track": int(track),
                        "anchor_frame": int(anchors["frame"].iloc[i]),
                        "label": str(label[i]),
                        "label_code": int(LABEL_TO_CODE[str(label[i])]),
                        "x1": float(x1[i]),
                        "y1": float(y1[i]),
                        "x2": float(x2[i]),
                        "y2": float(y2[i]),
                        "x1_px": float(x1[i] * width),
                        "y1_px": float(y1[i] * height),
                        "x2_px": float(x2[i] * width),
                        "y2_px": float(y2[i] * height),
                        "w_px": float((x2[i] - x1[i]) * width),
                        "h_px": float((y2[i] - y1[i]) * height),
                        "valid_rank": int(i * stride),
                        "track_clean_valid_rows": int(len(g)),
                        "track_first_frame": int(g["frame"].iloc[0]),
                        "width": width,
                        "height": height,
                    }
                )
        print("anchors built", stem, len(df), flush=True)

    anchors_df = pd.DataFrame(anchor_frames)
    anchors_df.insert(0, "anchor_id", np.arange(len(anchors_df), dtype=np.int64))
    anchors_df.to_parquet(args.out_dir / "rq2_anchors.parquet", index=False)

    counts = (
        anchors_df.groupby(["age", "label"]).size().unstack(fill_value=0).reindex(
            columns=CORE + ["Other"], fill_value=0
        )
    )
    counts["total"] = counts.sum(axis=1)
    counts.to_csv(args.out_dir / "rq2_anchor_counts.csv")
    print(anchors_df.groupby("age").size().to_string())
    print(counts.to_string())
    print(f"Total anchors: {len(anchors_df)} -> {args.out_dir / 'rq2_anchors.parquet'}")


if __name__ == "__main__":
    main()
