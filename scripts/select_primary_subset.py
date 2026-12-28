#!/usr/bin/env python3
"""Validate the Big Broiler primary subset (setup 1, ages 10/17/24) once downloaded.

Reads dataset_manifest.csv from the release folder, filters the planned 12 clips,
checks them against configs/primary_subset.json, writes:
  - analysis/primary_subset_manifest.csv
  - configs/video_disjoint_folds.json

Usage:
  python scripts/select_primary_subset.py --data-root ../big-broiler
  python scripts/select_primary_subset.py --manifest path/to/dataset_manifest.csv --skip-file-check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(os.environ.get("BIG_BROILER_DATA", ROOT.parent / "big-broiler"))
CONFIG_PATH = ROOT / "configs" / "primary_subset.json"


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def select_subset(manifest: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    crit = cfg["selection_criteria"]
    ages = crit["ages"]
    excluded_ids = set()
    for lo, hi in crit.get("exclude_video_id_ranges", []):
        excluded_ids.update(range(int(lo), int(hi) + 1))

    m = manifest.copy()
    m["video_id"] = m["video_id"].astype(int)
    m["setup_id"] = m["setup_id"].astype(int)
    m["age"] = m["age"].astype(int)
    m["width"] = m["width"].astype(int)
    m["way_of_tracking"] = m["way_of_tracking"].astype(int)

    sel = m[
        (m["setup_id"] == int(crit["setup_id"]))
        & (m["age"].isin(ages))
        & (m["width"] == int(crit["width"]))
        & (m["way_of_tracking"] == int(crit["way_of_tracking"]))
        & (~m["video_id"].isin(excluded_ids))
    ].copy()
    sel = sel.sort_values(["age", "stem"]).reset_index(drop=True)
    return sel


def validate(sel: pd.DataFrame, cfg: dict, config_path: Path) -> None:
    expected = cfg["expected"]
    n_by_age = sel.groupby("age")["stem"].count().to_dict()
    print("Selected videos:", len(sel))
    print("By age:", n_by_age)
    print(sel[["stem", "age", "num_tracks", "unique_frames", "width"]].to_string(index=False))

    if len(sel) != expected["videos"]:
        raise SystemExit(f"Expected {expected['videos']} videos, got {len(sel)}")
    for age in cfg["selection_criteria"]["ages"]:
        if n_by_age.get(age, 0) != expected["videos_per_age"]:
            raise SystemExit(f"Expected {expected['videos_per_age']} videos for age {age}, got {n_by_age.get(age, 0)}")

    config_stems = sorted(s for stems in cfg["stems_by_age"].values() for s in stems)
    selected_stems = sorted(sel["stem"].tolist())
    if selected_stems != config_stems:
        only_cfg = sorted(set(config_stems) - set(selected_stems))
        only_sel = sorted(set(selected_stems) - set(config_stems))
        raise SystemExit(
            f"Stem list differs from {config_path}.\n"
            f"  only in config: {only_cfg}\n  only in manifest selection: {only_sel}"
        )
    print("Stem list matches configs/primary_subset.json.")


def build_folds(sel: pd.DataFrame) -> dict:
    ages = sorted(sel["age"].unique().tolist())
    stems_by_age = {
        str(age): sorted(sel.loc[sel["age"] == age, "stem"].tolist()) for age in ages
    }
    lovo = []
    for age in ages:
        stems = stems_by_age[str(age)]
        for i, test_stem in enumerate(stems):
            lovo.append(
                {
                    "age": int(age),
                    "fold": i,
                    "test_videos": [test_stem],
                    "train_videos": [s for s in stems if s != test_stem],
                }
            )
    cross_age = []
    for train_age in ages:
        for test_age in ages:
            if train_age == test_age:
                continue
            cross_age.append(
                {
                    "train_age": int(train_age),
                    "test_age": int(test_age),
                    "train_videos": stems_by_age[str(train_age)],
                    "test_videos": stems_by_age[str(test_age)],
                }
            )
    return {
        "protocol": "video_disjoint",
        "notes": [
            "LOVO = leave-one-video-out within an age (3 train / 1 test). Primary in-age generalization protocol.",
            "cross_age = train on all 4 videos of one age, test on all 4 videos of another age. Pilot precision only (n=4 video clusters per cell).",
            "Never use track-level random splits for claims about unseen videos or ages."
        ],
        "stems_by_age": stems_by_age,
        "within_age_lovo": lovo,
        "cross_age": cross_age,
    }


def check_files(sel: pd.DataFrame, data_root: Path) -> None:
    missing = []
    for stem in sel["stem"]:
        ann = data_root / "annotations" / f"{stem}.csv"
        vid = data_root / "videos" / f"{stem}.mp4"
        if not ann.exists():
            missing.append(str(ann))
        if not vid.exists():
            missing.append(str(vid))
    if missing:
        print(f"WARNING: {len(missing)} expected files not found under {data_root}:")
        for p in missing[:8]:
            print("  -", p)
        if len(missing) > 8:
            print(f"  ... and {len(missing) - 8} more")
        print("The selection table and folds were still written.")
    else:
        print(f"All 24 expected files exist under {data_root}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=None, help="Override dataset_manifest.csv path")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--skip-file-check", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest or (args.data_root / "dataset_manifest.csv")
    if not manifest_path.exists():
        raise SystemExit(
            f"Manifest not found: {manifest_path}\n"
            "Pass --data-root pointing to the unzipped big-broiler folder or --manifest explicitly."
        )

    cfg = load_config(args.config)
    manifest = pd.read_csv(manifest_path)
    sel = select_subset(manifest, cfg)
    validate(sel, cfg, args.config)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "primary_subset_manifest.csv"
    sel.to_csv(out_csv, index=False)
    print("Wrote", out_csv)

    folds = build_folds(sel)
    folds_path = ROOT / "configs" / "video_disjoint_folds.json"
    with open(folds_path, "w", encoding="utf-8") as f:
        json.dump(folds, f, ensure_ascii=False, indent=2)
    print("Wrote", folds_path)

    if not args.skip_file_check:
        check_files(sel, args.data_root)


if __name__ == "__main__":
    main()
