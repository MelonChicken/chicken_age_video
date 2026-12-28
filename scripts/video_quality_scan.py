#!/usr/bin/env python3
"""Scan the 12 primary videos for blur/grey damaged frames at 1 fps via ffmpeg.

Outputs (default analysis/):
  - video_quality_frames.csv      : every 1 fps sample (stem, age, sample_sec, frame, lap_var, gray_mean, gray_std, is_bad)
  - video_quality_bad_ranges.csv  : contiguous bad frame ranges per video (25 fps frames)
  - video_quality_scan.csv        : per-video summary

A sample is flagged bad when Laplacian variance < 0.5 * per-video median
(blur/grey corruption seen in early frames of some clips). The 1 fps samples
are expanded to 25-frame blocks for the ranges file.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "primary_subset.json"
FPS = 25
SCAN_W, SCAN_H = 320, 180


def scan_one(video: Path, stem: str, age: int) -> tuple[list[dict], list[dict], dict]:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video),
        "-vf", f"fps=1,scale={SCAN_W}:{SCAN_H},format=gray",
        "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    if raw.size % (SCAN_W * SCAN_H) != 0:
        raise RuntimeError(f"unexpected raw size for {stem}: {raw.size}")
    frames = raw.reshape(-1, SCAN_H, SCAN_W)
    lap = np.array([cv2.Laplacian(f, cv2.CV_64F).var() for f in frames], dtype=float)
    flat = frames.reshape(len(frames), -1)
    means = flat.mean(axis=1)
    stds = flat.std(axis=1)
    med = float(np.median(lap))
    thresh = 0.5 * med
    bad = lap < thresh
    frame_rows = []
    for k in range(len(frames)):
        frame_rows.append(
            {
                "stem": stem,
                "age": age,
                "sample_sec": k,
                "frame": k * FPS,
                "lap_var": float(lap[k]),
                "gray_mean": float(means[k]),
                "gray_std": float(stds[k]),
                "is_bad": bool(bad[k]),
            }
        )
    # contiguous bad samples -> 25-frame ranges
    ranges = []
    k = 0
    while k < len(bad):
        if not bad[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(bad) and bad[j + 1]:
            j += 1
        ranges.append((k * FPS, j * FPS + (FPS - 1)))
        k = j + 1
    range_rows = []
    for a, b in ranges:
        range_rows.append(
            {
                "stem": stem,
                "age": age,
                "start_frame": int(a),
                "end_frame": int(b),
                "duration_sec": float((b - a + 1) / FPS),
            }
        )
    summary = {
        "stem": stem,
        "age": age,
        "n_frames_expected": None,
        "sampled_secs": int(len(frames)),
        "median_lap": med,
        "threshold_lap": thresh,
        "min_lap": float(lap.min()),
        "bad_sampled": int(bad.sum()),
        "bad_ranges": str(ranges),
        "bad_frames_total": int(sum(b - a + 1 for a, b in ranges)),
    }
    return frame_rows, range_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "big-broiler")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    stems = [s for age in sorted(cfg["stems_by_age"], key=int) for s in cfg["stems_by_age"][age]]

    # annotation summary for bad ranges
    ann_counts = {}
    for stem in stems:
        df = pd.read_csv(args.data_root / "annotations" / f"{stem}.csv", usecols=["frame"], low_memory=False)
        ann_counts[stem] = (df["frame"].to_numpy(), len(df), int(df["frame"].nunique()))

    all_frames, all_ranges, summaries = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(scan_one, args.data_root / "videos" / f"{stem}.mp4", stem, int(stem.split("_")[2])): stem
            for stem in stems
        }
        for fut in as_completed(futs):
            stem = futs[fut]
            frs, rrs, summ = fut.result()
            all_frames.extend(frs)
            all_ranges.extend(rrs)
            summaries.append(summ)
            print("scanned", stem, "median_lap", round(summ["median_lap"], 1), "bad_sec", summ["bad_sampled"], "ranges", summ["bad_ranges"], flush=True)

    frame_df = pd.DataFrame(all_frames).sort_values(["age", "stem", "sample_sec"]).reset_index(drop=True)
    frame_df.to_csv(args.out_dir / "video_quality_frames.csv", index=False)
    range_df = pd.DataFrame(all_ranges, columns=["stem", "age", "start_frame", "end_frame", "duration_sec"])
    range_df = range_df.sort_values(["age", "stem", "start_frame"]).reset_index(drop=True)
    range_df.to_csv(args.out_dir / "video_quality_bad_ranges.csv", index=False)

    sum_by_stem = {s["stem"]: s for s in summaries}
    extra = []
    for _, r in range_df.iterrows():
        stem = r["stem"]
        ann_frames, n_rows, n_uniq = ann_counts[stem]
        in_bad = ann_frames[(ann_frames >= r["start_frame"]) & (ann_frames <= r["end_frame"])]
        extra.append(int(len(in_bad)))
    if extra:
        range_df["ann_rows_in_range"] = extra
        range_df.to_csv(args.out_dir / "video_quality_bad_ranges.csv", index=False)

    rows = []
    for stem in stems:
        s = dict(sum_by_stem[stem])
        ann_frames, n_rows, n_uniq = ann_counts[stem]
        rs = sum_by_stem[stem]["bad_ranges"]
        ranges_list = eval(rs) if rs != "[]" else []
        n_ann_bad = 0
        for a, b in ranges_list:
            n_ann_bad += int(((ann_frames >= a) & (ann_frames <= b)).sum())
        s["ann_rows_in_bad_ranges"] = n_ann_bad
        s["ann_rows"] = n_rows
        s["ann_rows_pct_in_bad_ranges"] = 100.0 * n_ann_bad / n_rows
        rows.append(s)
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(args.out_dir / "video_quality_scan.csv", index=False)
    print(summary_df[["stem", "age", "median_lap", "bad_sampled", "bad_ranges", "ann_rows_in_bad_ranges", "ann_rows_pct_in_bad_ranges"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
