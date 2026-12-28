#!/usr/bin/env python3
"""Annotation-only descriptive statistics for the 12-clip primary subset.

Run after the labelled Big Broiler release is unzipped:

  python scripts/annotation_stats.py --data-root ../big-broiler

Reads the 12 CSVs listed in configs/primary_subset.json and writes to analysis/:
  - primary_video_summary.csv
  - primary_class_frames.csv
  - primary_class_segments.csv
  - primary_transitions.csv
  - primary_descriptive_by_age.csv

No video frames or facility ROIs are needed. Facility proximity (NearFeeder /
NearDrinker) was removed in protocol v2; see docs/experiment_protocol_v2.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "primary_subset.json"
FPS = 25
WIDTH_TO_HEIGHT = {2688: 1520, 1920: 1080, 1910: 1080}
IGNORE_ACTIONS = {"Out_Of_Sight", "Video_Problem"}


def parse_age(stem: str) -> int:
    return int(stem.split("_")[2])


def parse_dims(stem: str) -> tuple[int, int]:
    w = int(stem.split("_")[3])
    return w, WIDTH_TO_HEIGHT.get(w, 1080)


def segments_for_track(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("frame", kind="stable").reset_index(drop=True)
    action = g["actions_ground"].fillna("").astype(str).str.strip()
    new_seg = (g["frame"].diff() != 1) | (action != action.shift())
    g = g.assign(_action=action, _seg=new_seg.cumsum())
    out = (
        g.groupby(["_seg", "_action"], sort=False)
        .size()
        .reset_index(name="frames")
    )
    return out[out["_action"] != ""]


def transitions_for_track(g: pd.DataFrame) -> tuple[int, int]:
    """Return (transitions, valid_frames) using valid consecutive frame pairs."""
    g = g.sort_values("frame", kind="stable").reset_index(drop=True)
    action = g["actions_ground"].fillna("").astype(str).str.strip()
    valid = (action != "") & (~action.isin(IGNORE_ACTIONS))
    frame = g["frame"]
    consecutive = frame.diff() == 1
    both_valid = valid & valid.shift(fill_value=False) & consecutive
    changed = action != action.shift()
    transitions = int((both_valid & changed).sum())
    return transitions, int(valid.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "big-broiler")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    stems = [s for age in sorted(cfg["stems_by_age"], key=int) for s in cfg["stems_by_age"][age]]
    ann_dir = args.data_root / "annotations"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    video_rows = []
    class_frames = []
    class_segments = []
    transition_rows = []

    for stem in stems:
        path = ann_dir / f"{stem}.csv"
        if not path.exists():
            raise SystemExit(f"Missing annotation CSV: {path}")
        age = parse_age(stem)
        width, height = parse_dims(stem)
        df = pd.read_csv(path, low_memory=False)
        df["actions_ground"] = df["actions_ground"].fillna("").astype(str).str.strip()
        df["postures_ground"] = df["postures_ground"].fillna("").astype(str).str.strip()
        df["w_px"] = (df["x2"] - df["x1"]) * width
        df["h_px"] = (df["y2"] - df["y1"]) * height

        act = df["actions_ground"]
        labeled = act != ""
        oos = act == "Out_Of_Sight"
        vp = act == "Video_Problem"
        valid = labeled & (~act.isin(IGNORE_ACTIONS))

        vc = act[labeled].value_counts()
        for a, n in vc.items():
            class_frames.append({"age": age, "stem": stem, "action": a, "frames": int(n)})

        n_trans = 0
        n_valid_frames = 0
        for _track, g in df.groupby("track", sort=False):
            segs = segments_for_track(g)
            if not segs.empty:
                n = segs["frames"].to_numpy()
                a = segs["_action"].to_numpy()
                for action_name in pd.unique(a):
                    vals = n[a == action_name]
                    sec = vals / FPS
                    class_segments.append(
                        {
                            "age": age,
                            "stem": stem,
                            "action": action_name,
                            "n_segments": int(len(vals)),
                            "total_sec": float(sec.sum()),
                            "mean_sec": float(sec.mean()),
                            "median_sec": float(np.median(sec)),
                            "p90_sec": float(np.quantile(sec, 0.9)),
                        }
                    )
            tr, vf = transitions_for_track(g)
            n_trans += tr
            n_valid_frames += vf
        transition_rows.append(
            {
                "stem": stem,
                "age": age,
                "transitions": n_trans,
                "valid_frames": n_valid_frames,
                "valid_bird_minutes": n_valid_frames / FPS / 60.0,
                "transitions_per_bird_min": n_trans / (n_valid_frames / FPS / 60.0) if n_valid_frames else np.nan,
            }
        )

        video_rows.append(
            {
                "stem": stem,
                "age": age,
                "width": width,
                "height": height,
                "rows": int(len(df)),
                "tracks": int(df["track"].nunique()),
                "unique_frames": int(df["frame"].nunique()),
                "labeled_rows": int(labeled.sum()),
                "blank_rows": int((~labeled).sum()),
                "blank_pct": float(100 * (~labeled).mean()),
                "oos_rows": int(oos.sum()),
                "oos_pct": float(100 * oos.mean()),
                "video_problem_rows": int(vp.sum()),
                "video_problem_pct": float(100 * vp.mean()),
                "valid_rows": int(valid.sum()),
                "valid_pct": float(100 * valid.mean()),
                "posture_nonempty_frac": float((df["postures_ground"] != "").mean()),
                "posture_values": ";".join(sorted(set(df["postures_ground"]) - {""})),
                "bbox_w_mean_px": float(df["w_px"].mean()),
                "bbox_h_mean_px": float(df["h_px"].mean()),
                "bbox_area_mean_px2": float((df["w_px"] * df["h_px"]).mean()),
                "observed_sec_per_track": float(len(df) / df["track"].nunique() / FPS),
            }
        )

    vs = pd.DataFrame(video_rows)
    cf = pd.DataFrame(class_frames)
    cs = pd.DataFrame(class_segments)
    tr = pd.DataFrame(transition_rows)

    vs.to_csv(args.out_dir / "primary_video_summary.csv", index=False)
    cf.to_csv(args.out_dir / "primary_class_frames.csv", index=False)
    cs.to_csv(args.out_dir / "primary_class_segments.csv", index=False)
    tr.to_csv(args.out_dir / "primary_transitions.csv", index=False)

    rows = []
    for age, gv in vs.groupby("age"):
        gc = cf[cf["age"] == age]
        gs = cs[(cs["age"] == age) & (~cs["action"].isin(IGNORE_ACTIONS))]
        gt = tr[tr["age"] == age]
        valid_frames = gv["valid_rows"].sum()
        class_tot = gc.groupby("action")["frames"].sum()

        def pct(action: str) -> float:
            return float(100 * class_tot.get(action, 0) / valid_frames) if valid_frames else np.nan

        def seg_mean(action: str) -> float:
            sub = gs[gs["action"] == action]
            tot = sub["total_sec"].sum()
            n = sub["n_segments"].sum()
            return float(tot / n) if n else np.nan

        core = gs[~gs["action"].isin(["Other"])]
        rows.append(
            {
                "age": int(age),
                "videos": int(len(gv)),
                "tracks": int(gv["tracks"].sum()),
                "annotation_rows": int(gv["rows"].sum()),
                "unique_frames": int(gv["unique_frames"].sum()),
                "blank_pct": float(100 * gv["blank_rows"].sum() / gv["rows"].sum()),
                "oos_pct_of_rows": float(100 * gv["oos_rows"].sum() / gv["rows"].sum()),
                "video_problem_pct_of_rows": float(100 * gv["video_problem_rows"].sum() / gv["rows"].sum()),
                "valid_pct_of_rows": float(100 * gv["valid_rows"].sum() / gv["rows"].sum()),
                "eat_pct_valid": pct("Eat"),
                "drink_pct_valid": pct("Drink"),
                "inactive_pct_valid": pct("Inactive"),
                "explor_forag_pct_valid": pct("Explor_Forag"),
                "preening_pct_valid": pct("Preening"),
                "mean_observed_sec_per_track": float(gv["observed_sec_per_track"].mean()),
                "bbox_w_mean_px": float((gv["bbox_w_mean_px"] * gv["rows"]).sum() / gv["rows"].sum()),
                "bbox_h_mean_px": float((gv["bbox_h_mean_px"] * gv["rows"]).sum() / gv["rows"].sum()),
                "valid_bird_minutes": float(gt["valid_bird_minutes"].sum()),
                "transitions": int(gt["transitions"].sum()),
                "transitions_per_bird_min": float(gt["transitions"].sum() / gt["valid_bird_minutes"].sum()),
                "all_segment_mean_sec": float(gs["total_sec"].sum() / gs["n_segments"].sum()) if len(gs) else np.nan,
                "eat_segment_mean_sec": seg_mean("Eat"),
                "drink_segment_mean_sec": seg_mean("Drink"),
                "core_segment_mean_sec": float(core["total_sec"].sum() / core["n_segments"].sum()) if len(core) else np.nan,
            }
        )
    desc = pd.DataFrame(rows)
    desc.to_csv(args.out_dir / "primary_descriptive_by_age.csv", index=False)

    print(desc.round(2).to_string(index=False))
    print(f"\nWrote outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
