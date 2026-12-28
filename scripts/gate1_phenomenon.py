#!/usr/bin/env python3
"""Gate 1 (v2, no facility ROI): age-dependent behavioural/spatial phenomenon check.

RQ1-proximity was removed in protocol v2. Gate 1 now checks whether behaviour
composition, temporal structure, and spatial concentration differ markedly by age
(10 vs 24 days) before any RQ2 model is trained.

Outputs (default analysis/):
  - gate1_video_metrics.csv   : per-video metrics
  - gate1_age_summary.csv     : per-age metrics (pooled + equal-video mean)
  - gate1_gate_tests.csv      : 10 vs 24 contrasts with video-cluster bootstrap CI
  - gate1_missingness_bounds.csv
  - gate1_report.md           : human-readable decision report

No video frames, ROI, or learned models are used.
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
DEFAULT_IGNORE = {"", "Out_Of_Sight", "Video_Problem"}
CORE = ["Eat", "Drink", "Inactive", "Locomotion", "Explor_Forag", "Preening"]
GRID_W, GRID_H = 32, 18
MI_GX, MI_GY = 16, 9
FIXED_WINDOW_SEC = 20


def parse_age(stem: str) -> int:
    return int(stem.split("_")[2])


def valid_segments_for_track(g: pd.DataFrame, ignore: set[str]) -> pd.DataFrame:
    """Segments over valid labels; any invalid frame, frame gap, or label change breaks."""
    g = g.sort_values("frame", kind="stable").reset_index(drop=True)
    action = g["actions_ground"].fillna("").astype(str).str.strip()
    valid = ~action.isin(ignore)
    same_as_prev = (action == action.shift()) & (g["frame"].diff() == 1) & valid & valid.shift(fill_value=False)
    seg_id = (~same_as_prev).cumsum()
    v = g.loc[valid].assign(_action=action[valid], _seg=seg_id[valid])
    return v.groupby(["_seg", "_action"], sort=False).size().reset_index(name="frames")


def transitions_for_track(g: pd.DataFrame, ignore: set[str], frame_mask: np.ndarray | None = None) -> tuple[int, int]:
    if frame_mask is not None:
        g = g.loc[frame_mask]
    if len(g) == 0:
        return 0, 0
    g = g.sort_values("frame", kind="stable").reset_index(drop=True)
    action = g["actions_ground"].fillna("").astype(str).str.strip()
    valid = ~action.isin(ignore)
    consecutive = g["frame"].diff() == 1
    both_valid = valid & valid.shift(fill_value=False) & consecutive
    changed = action != action.shift()
    return int((both_valid & changed).sum()), int(valid.sum())


def spatial_metrics(x: np.ndarray, y: np.ndarray) -> dict:
    ix = np.clip((x * GRID_W).astype(int), 0, GRID_W - 1)
    iy = np.clip((y * GRID_H).astype(int), 0, GRID_H - 1)
    cell = iy * GRID_W + ix
    cnt = np.bincount(cell, minlength=GRID_W * GRID_H).astype(float)
    p = cnt / cnt.sum()
    nz = p[p > 0]
    h = float(-(nz * np.log2(nz)).sum())
    h_norm = h / np.log2(GRID_W * GRID_H)
    top_n = max(1, int(round(0.10 * GRID_W * GRID_H)))
    top_share = float(np.sort(p)[-top_n:].sum())
    return {
        "H_norm": h_norm,
        "top10_share": top_share,
        "occupied_cells": int((cnt > 0).sum()),
    }


def spatial_mutual_info(actions: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    codes = np.array([CORE.index(v) if v in CORE else len(CORE) for v in actions])
    n = len(codes)
    ix = np.clip((x * MI_GX).astype(int), 0, MI_GX - 1)
    iy = np.clip((y * MI_GY).astype(int), 0, MI_GY - 1)
    cell = iy * MI_GX + ix
    pa = np.bincount(codes, minlength=len(CORE) + 1) / n
    pa = pa[pa > 0]
    h_a = float(-(pa * np.log2(pa)).sum())
    h_ac = 0.0
    for c in np.unique(cell):
        mask = cell == c
        ns = int(mask.sum())
        pc = ns / n
        pa_c = np.bincount(codes[mask], minlength=len(CORE) + 1) / ns
        pa_c = pa_c[pa_c > 0]
        h_ac += pc * float(-(pa_c * np.log2(pa_c)).sum())
    return float((h_a - h_ac) / h_a) if h_a > 0 else np.nan


def video_metric_bootstrap(
    v10: np.ndarray, v24: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict:
    """Resample videos independently within age; equal-video mean contrast."""
    i10 = v10[rng.integers(0, len(v10), size=(n_boot, len(v10)))].mean(axis=1)
    i24 = v24[rng.integers(0, len(v24), size=(n_boot, len(v24)))].mean(axis=1)
    diff = i24 - i10
    ratio = i24 / i10
    return {
        "ci_diff_low": float(np.quantile(diff, 0.025)),
        "ci_diff_high": float(np.quantile(diff, 0.975)),
        "ci_ratio_low": float(np.quantile(ratio, 0.025)),
        "ci_ratio_high": float(np.quantile(ratio, 0.975)),
        "p_diff_neg": float((diff < 0).mean()),
        "p_diff_pos": float((diff > 0).mean()),
    }


def pooled_ratio_bootstrap(
    counts10: np.ndarray,
    denom10: np.ndarray,
    counts24: np.ndarray,
    denom24: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> dict:
    """Cluster bootstrap for pooled proportions and odds ratio (resample videos)."""
    counts10 = np.asarray(counts10, dtype=float)
    denom10 = np.asarray(denom10, dtype=float)
    counts24 = np.asarray(counts24, dtype=float)
    denom24 = np.asarray(denom24, dtype=float)
    b10 = rng.integers(0, len(counts10), size=(n_boot, len(counts10)))
    b24 = rng.integers(0, len(counts24), size=(n_boot, len(counts24)))
    c10 = counts10[b10].sum(axis=1)
    n10 = denom10[b10].sum(axis=1)
    c24 = counts24[b24].sum(axis=1)
    n24 = denom24[b24].sum(axis=1)
    p10, p24 = c10 / n10, c24 / n24
    diff = p24 - p10
    odds10 = c10 / np.maximum(n10 - c10, 1)
    odds24 = c24 / np.maximum(n24 - c24, 1)
    orr = odds24 / np.maximum(odds10, 1e-12)
    return {
        "p10_ci_low": float(np.quantile(p10, 0.025)),
        "p10_ci_high": float(np.quantile(p10, 0.975)),
        "p24_ci_low": float(np.quantile(p24, 0.025)),
        "p24_ci_high": float(np.quantile(p24, 0.975)),
        "ci_diff_low": float(np.quantile(diff, 0.025)),
        "ci_diff_high": float(np.quantile(diff, 0.975)),
        "ci_or_low": float(np.quantile(orr, 0.025)),
        "ci_or_high": float(np.quantile(orr, 0.975)),
    }


def pair_consistency(v10: np.ndarray, v24: np.ndarray) -> tuple[int, int, float]:
    expected_sign = np.sign(v24.mean() - v10.mean())
    if expected_sign == 0:
        return 0, len(v10) * len(v24), 0.0
    n_match = int(sum(np.sign(y - x) == expected_sign for x in v10 for y in v24))
    total = len(v10) * len(v24)
    return n_match, total, n_match / total


def load_video(path: Path, stem: str, bad_ranges: list[tuple[int, int]] | None = None) -> dict:
    age = parse_age(stem)
    df = pd.read_csv(path, low_memory=False)
    df["frame"] = df["frame"].astype(np.int64)
    df["track"] = df["track"].astype(np.int64)
    df["actions_ground"] = df["actions_ground"].fillna("").astype(str).str.strip()
    bad_ranges = bad_ranges or []
    bad_frame = np.zeros(len(df), dtype=bool)
    for a, b in bad_ranges:
        bad_frame |= (df["frame"].to_numpy() >= a) & (df["frame"].to_numpy() <= b)
    quality_bad_rows = int(bad_frame.sum())
    if quality_bad_rows:
        df = df.loc[~bad_frame].reset_index(drop=True)
    act = df["actions_ground"]
    width = int(stem.split("_")[3])
    height = 1520 if width == 2688 else 1080
    x1, x2 = df["x1"].to_numpy(), df["x2"].to_numpy()
    y1, y2 = df["y1"].to_numpy(), df["y2"].to_numpy()
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w_px = (x2 - x1) * width
    h_px = (y2 - y1) * height

    labeled = act != ""
    oos = act == "Out_Of_Sight"
    vp = act == "Video_Problem"
    valid = ~act.isin(DEFAULT_IGNORE)
    df = df.assign(_cx=cx, _cy=cy, _valid=valid, _labeled=labeled)

    counts = {a: int((act == a).sum()) for a in CORE + ["Other"]}
    # other = labeled valid but not core
    counts["Other"] = int((valid & ~act.isin(CORE)).sum())
    valid_n = int(valid.sum())

    seg_rows = []
    n_trans = 0
    n_valid_frames = 0
    win_trans = 0
    win_valid = 0
    win_counts = {"Eat": 0, "Drink": 0}
    win_max_frames = FIXED_WINDOW_SEC * FPS

    for _track, g in df.groupby("track", sort=False):
        segs = valid_segments_for_track(g, DEFAULT_IGNORE)
        if not segs.empty:
            seg_rows.append(segs)
        tr, vf = transitions_for_track(g, DEFAULT_IGNORE)
        n_trans += tr
        n_valid_frames += vf
        fmin = int(g["frame"].min())
        wmask = (g["frame"].to_numpy() >= fmin) & (g["frame"].to_numpy() < fmin + win_max_frames)
        gw = g.loc[wmask]
        wtr, wvf = transitions_for_track(gw, DEFAULT_IGNORE)
        win_trans += wtr
        win_valid += wvf
        wa = gw["actions_ground"]
        win_counts["Eat"] += int((wa == "Eat").sum())
        win_counts["Drink"] += int((wa == "Drink").sum())

    segs_all = pd.concat(seg_rows, ignore_index=True) if seg_rows else pd.DataFrame(columns=["_seg", "_action", "frames"])

    def seg_mean(action: str) -> float:
        s = segs_all[segs_all["_action"] == action]
        n = int(s["frames"].sum())
        return float(s["frames"].sum() / FPS / len(s)) if len(s) else np.nan

    def seg_median(action: str) -> float:
        s = segs_all[segs_all["_action"] == action]
        return float(np.median(s["frames"].to_numpy() / FPS)) if len(s) else np.nan

    valid_pos = df["_valid"].to_numpy()
    x_v = cx[valid_pos]
    y_v = cy[valid_pos]
    a_v = act[valid_pos].to_numpy()
    spatial = spatial_metrics(x_v, y_v)
    mi = spatial_mutual_info(a_v, x_v, y_v)
    act_spatial = {}
    for action in ["Eat", "Drink"]:
        m = a_v == action
        if m.sum() >= 50:
            sm = spatial_metrics(x_v[m], y_v[m])
            act_spatial[action] = sm

    row = {
        "stem": stem,
        "age": age,
        "quality_bad_rows_excluded": quality_bad_rows,
        "rows": int(len(df)),
        "tracks": int(df["track"].nunique()),
        "valid_rows": valid_n,
        "valid_pct": 100.0 * valid_n / len(df),
        "blank_rows": int((~labeled).sum()),
        "blank_pct": 100.0 * (~labeled).mean(),
        "oos_rows": int(oos.sum()),
        "vp_rows": int(vp.sum()),
        "eat_frames": counts["Eat"],
        "drink_frames": counts["Drink"],
        "eat_pct": 100.0 * counts["Eat"] / valid_n,
        "drink_pct": 100.0 * counts["Drink"] / valid_n,
        "valid_bird_minutes": valid_n / FPS / 60.0,
        "transitions": n_trans,
        "transitions_per_bird_min": n_trans / (valid_n / FPS / 60.0),
        "eat_seg_mean_sec": seg_mean("Eat"),
        "eat_seg_median_sec": seg_median("Eat"),
        "drink_seg_mean_sec": seg_mean("Drink"),
        "drink_seg_median_sec": seg_median("Drink"),
        "eat_n_segments": int(len(segs_all[segs_all["_action"] == "Eat"])),
        "drink_n_segments": int(len(segs_all[segs_all["_action"] == "Drink"])),
        "bbox_w_mean_px": float(w_px.mean()),
        "bbox_h_mean_px": float(h_px.mean()),
        "spatial_mi": mi,
        "spatial_H_norm": spatial["H_norm"],
        "spatial_top10_share": spatial["top10_share"],
        "spatial_occupied_cells": spatial["occupied_cells"],
        "eat_H_norm": act_spatial.get("Eat", {}).get("H_norm", np.nan),
        "eat_top10_share": act_spatial.get("Eat", {}).get("top10_share", np.nan),
        "eat_occupied_cells": act_spatial.get("Eat", {}).get("occupied_cells", np.nan),
        "drink_H_norm": act_spatial.get("Drink", {}).get("H_norm", np.nan),
        "drink_top10_share": act_spatial.get("Drink", {}).get("top10_share", np.nan),
        "drink_occupied_cells": act_spatial.get("Drink", {}).get("occupied_cells", np.nan),
        # fixed 20s window
        "win20_valid_bird_minutes": win_valid / FPS / 60.0,
        "win20_eat_pct": 100.0 * win_counts["Eat"] / win_valid if win_valid else np.nan,
        "win20_drink_pct": 100.0 * win_counts["Drink"] / win_valid if win_valid else np.nan,
        "win20_transitions_per_bird_min": win_trans / (win_valid / FPS / 60.0) if win_valid else np.nan,
        # missingness bounds (over non-OOS/VP rows, blanks counted as unknown)
        "nonignore_rows": int((~act.isin({"Out_Of_Sight", "Video_Problem"})).sum()),
        "eat_lower_pct": 100.0 * counts["Eat"] / int((~act.isin({"Out_Of_Sight", "Video_Problem"})).sum()),
        "eat_upper_pct": 100.0 * (counts["Eat"] + int((~labeled).sum())) / int((~act.isin({"Out_Of_Sight", "Video_Problem"})).sum()),
        "drink_lower_pct": 100.0 * counts["Drink"] / int((~act.isin({"Out_Of_Sight", "Video_Problem"})).sum()),
        "drink_upper_pct": 100.0 * (counts["Drink"] + int((~labeled).sum())) / int((~act.isin({"Out_Of_Sight", "Video_Problem"})).sum()),
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "big-broiler")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument(
        "--quality-ranges",
        type=Path,
        default=ROOT / "analysis" / "video_quality_bad_ranges.csv",
        help="Bad-frame ranges CSV from video_quality_scan.py (ignored if absent)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    stems = [s for age in sorted(cfg["stems_by_age"], key=int) for s in cfg["stems_by_age"][age]]

    bad_by_stem: dict[str, list[tuple[int, int]]] = {}
    quality_note = "품질 마스크 미적용"
    if args.quality_ranges.exists():
        qdf = pd.read_csv(args.quality_ranges)
        for _, q in qdf.iterrows():
            bad_by_stem.setdefault(str(q["stem"]), []).append((int(q["start_frame"]), int(q["end_frame"])))
        quality_note = f"손상 프레임 마스크 적용: {args.quality_ranges.name} (영상별 bad frame 범위 제외)"

    rows = []
    for stem in stems:
        rows.append(load_video(args.data_root / "annotations" / f"{stem}.csv", stem, bad_by_stem.get(stem, [])))
        print("loaded", stem, flush=True)
    v = pd.DataFrame(rows)
    v.to_csv(args.out_dir / "gate1_video_metrics.csv", index=False)

    # age summary
    metric_cols = [
        "valid_rows", "tracks", "blank_pct", "valid_pct",
        "eat_pct", "drink_pct", "transitions_per_bird_min",
        "eat_seg_mean_sec", "eat_seg_median_sec", "drink_seg_mean_sec", "drink_seg_median_sec",
        "bbox_w_mean_px", "bbox_h_mean_px", "spatial_mi",
        "eat_top10_share", "eat_H_norm", "drink_top10_share", "drink_H_norm",
        "win20_eat_pct", "win20_drink_pct", "win20_transitions_per_bird_min",
    ]
    age_rows = []
    for age, g in v.groupby("age"):
        r = {"age": int(age), "videos": len(g)}
        for c in metric_cols:
            r[f"{c}_video_mean"] = float(g[c].mean())
            r[f"{c}_video_sd"] = float(g[c].std(ddof=1))
        # pooled rates
        tv = g["valid_rows"].sum()
        r["eat_pct_pooled"] = 100.0 * g["eat_frames"].sum() / tv
        r["drink_pct_pooled"] = 100.0 * g["drink_frames"].sum() / tv
        r["transitions_per_bird_min_pooled"] = g["transitions"].sum() / g["valid_bird_minutes"].sum()
        r["eat_seg_mean_sec_pooled"] = float(
            (g["eat_seg_mean_sec"] * g["eat_n_segments"]).sum() / g["eat_n_segments"].sum()
        ) if g["eat_n_segments"].sum() else np.nan
        r["drink_seg_mean_sec_pooled"] = float(
            (g["drink_seg_mean_sec"] * g["drink_n_segments"]).sum() / g["drink_n_segments"].sum()
        ) if g["drink_n_segments"].sum() else np.nan
        r["valid_bird_minutes_total"] = g["valid_bird_minutes"].sum()
        r["spatial_mi_min"] = float(g["spatial_mi"].min())
        r["eat_top10_share_min"] = float(g["eat_top10_share"].min())
        r["drink_top10_share_min"] = float(g["drink_top10_share"].min())
        r["eat_H_norm_max"] = float(g["eat_H_norm"].max())
        r["drink_H_norm_max"] = float(g["drink_H_norm"].max())
        age_rows.append(r)
    age_summary = pd.DataFrame(age_rows)
    age_summary.to_csv(args.out_dir / "gate1_age_summary.csv", index=False)

    # bootstrap tests 10 vs 24 (video-cluster)
    rng = np.random.default_rng(args.seed)
    v10 = v[v["age"] == 10].reset_index(drop=True)
    v24 = v[v["age"] == 24].reset_index(drop=True)
    tests = []
    test_specs = [
        ("eat_pct", "prevalence_pct", "lower"),
        ("drink_pct", "prevalence_pct", "lower"),
        ("win20_eat_pct", "fixed20_prevalence_pct", "lower"),
        ("win20_drink_pct", "fixed20_prevalence_pct", "lower"),
        ("transitions_per_bird_min", "transition_rate", "lower"),
        ("win20_transitions_per_bird_min", "fixed20_transition_rate", "lower"),
        ("eat_seg_mean_sec", "segment_duration_sec", "higher"),
        ("drink_seg_mean_sec", "segment_duration_sec", "higher"),
        ("spatial_mi", "spatial_structure", "two_sided"),
        ("eat_top10_share", "spatial_structure", "two_sided"),
        ("drink_top10_share", "spatial_structure", "two_sided"),
        ("eat_H_norm", "spatial_structure", "two_sided"),
        ("drink_H_norm", "spatial_structure", "two_sided"),
        ("bbox_w_mean_px", "bbox", "higher"),
        ("bbox_h_mean_px", "bbox", "higher"),
    ]
    for col, family, direction in test_specs:
        a = v10[col].to_numpy(dtype=float)
        b = v24[col].to_numpy(dtype=float)
        bm = video_metric_bootstrap(a, b, args.n_boot, rng)
        m10 = float(a.mean())
        m24 = float(b.mean())
        n_match, total, frac = pair_consistency(a, b)
        tests.append(
            {
                "metric": col,
                "family": family,
                "direction_preregistered": direction,
                "mean_10": m10,
                "mean_24": m24,
                "diff_24_minus_10": m24 - m10,
                "ratio_24_over_10": m24 / m10 if m10 != 0 else np.nan,
                "ci_diff_low": bm["ci_diff_low"],
                "ci_diff_high": bm["ci_diff_high"],
                "ci_ratio_low": bm["ci_ratio_low"],
                "ci_ratio_high": bm["ci_ratio_high"],
                "pairs_same_direction": n_match,
                "pairs_total": total,
                "pairs_fraction": frac,
            }
        )
    tests_df = pd.DataFrame(tests)

    # pooled prevalence, OR and CI (video-cluster bootstrap)
    pooled_tests = []
    for metric, prefix in [("eat", "eat"), ("drink", "drink"), ("win20_eat", "win20_eat"), ("win20_drink", "win20_drink")]:
        if metric.startswith("win20"):
            c10 = v10[f"win20_{metric.split('_')[1]}_pct"] / 100.0 * (v10["win20_valid_bird_minutes"] * FPS * 60.0)
            d10 = v10["win20_valid_bird_minutes"] * FPS * 60.0
            c24 = v24[f"win20_{metric.split('_')[1]}_pct"] / 100.0 * (v24["win20_valid_bird_minutes"] * FPS * 60.0)
            d24 = v24["win20_valid_bird_minutes"] * FPS * 60.0
        else:
            c10, d10 = v10[f"{metric}_frames"].to_numpy(float), v10["valid_rows"].to_numpy(float)
            c24, d24 = v24[f"{metric}_frames"].to_numpy(float), v24["valid_rows"].to_numpy(float)
        bb = pooled_ratio_bootstrap(c10, d10, c24, d24, args.n_boot, rng)
        p10 = c10.sum() / d10.sum()
        p24 = c24.sum() / d24.sum()
        or_point = (p24 / (1 - p24)) / (p10 / (1 - p10)) if 0 < p10 < 1 and 0 < p24 < 1 else np.nan
        pooled_tests.append(
            {
                "metric": f"{metric}_pooled",
                "p10": float(p10),
                "p24": float(p24),
                "p10_ci_low": bb["p10_ci_low"],
                "p10_ci_high": bb["p10_ci_high"],
                "p24_ci_low": bb["p24_ci_low"],
                "p24_ci_high": bb["p24_ci_high"],
                "diff_24_minus_10": float(p24 - p10),
                "ci_diff_low": bb["ci_diff_low"],
                "ci_diff_high": bb["ci_diff_high"],
                "odds_ratio_24_vs_10": float(or_point) if or_point == or_point else np.nan,
                "ci_or_low": bb["ci_or_low"],
                "ci_or_high": bb["ci_or_high"],
            }
        )
    pooled_df = pd.DataFrame(pooled_tests)
    pooled_df.to_csv(args.out_dir / "gate1_pooled_prevalence.csv", index=False)

    # missingness bounds by age
    bound_rows = []
    for age, g in v.groupby("age"):
        for act in ["eat", "drink"]:
            num = g[f"{act}_frames"].sum()
            nonignore = g["nonignore_rows"].sum()
            blank = g["blank_rows"].sum()
            bound_rows.append(
                {
                    "age": int(age),
                    "action": act,
                    "valid_pct_of_nonignore": 100.0 * num / nonignore,
                    "lower_pct_blank_as_not_action": 100.0 * num / nonignore,
                    "upper_pct_blank_as_action": 100.0 * (num + blank) / nonignore,
                }
            )
    bounds = pd.DataFrame(bound_rows)
    bounds.to_csv(args.out_dir / "gate1_missingness_bounds.csv", index=False)

    # Gate 1 v2 decision
    def tval(metric: str) -> pd.Series:
        return tests_df.loc[tests_df["metric"] == metric].iloc[0]

    def pval(metric: str) -> pd.Series:
        return pooled_df.loc[pooled_df["metric"] == f"{metric}_pooled"].iloc[0]

    # G1-A: 10 vs 24 prevalence difference (pooled OR & equal-video diff CI), >=12/16 pairs, same direction,
    # robust to fixed20 window and missingness bounds.
    a_pass = {}
    for act in ["eat", "drink"]:
        t = tval(f"{act}_pct")
        pp = pval(act)
        diff = abs(t["diff_24_minus_10"])
        orv = pp["odds_ratio_24_vs_10"]
        effect = (diff >= 10.0) or (orv >= 1.5) or (orv <= 0.67)
        ci_excl = (t["ci_diff_low"] > 0) or (t["ci_diff_high"] < 0)
        # pooled CI too
        pci_excl = (pp["ci_diff_low"] > 0) or (pp["ci_diff_high"] < 0)
        consistent = t["pairs_same_direction"] >= 12
        tw = tval(f"win20_{act}_pct")
        win_same_dir = np.sign(tw["diff_24_minus_10"]) == np.sign(t["diff_24_minus_10"])
        win_ci_excl = (tw["ci_diff_low"] > 0) or (tw["ci_diff_high"] < 0)
        win_holds = win_same_dir and win_ci_excl
        b10 = bounds[(bounds["age"] == 10) & (bounds["action"] == act)].iloc[0]
        b24 = bounds[(bounds["age"] == 24) & (bounds["action"] == act)].iloc[0]
        if t["diff_24_minus_10"] < 0:
            bounds_sep = b24["upper_pct_blank_as_action"] < b10["lower_pct_blank_as_not_action"]
        else:
            bounds_sep = b24["lower_pct_blank_as_not_action"] > b10["upper_pct_blank_as_action"]
        a_pass[act] = bool(effect and ci_excl and pci_excl and consistent and win_holds and bounds_sep)

    # G1-B: temporal dynamics (duration OR transitions), >=12/16 pairs and CI excludes null.
    b_pass = {}
    for metric in ["eat_seg_mean_sec", "drink_seg_mean_sec", "transitions_per_bird_min"]:
        t = tval(metric)
        if metric == "transitions_per_bird_min":
            effect = (t["ratio_24_over_10"] >= 1.5) or (t["ratio_24_over_10"] <= 0.67)
        else:
            effect = t["ratio_24_over_10"] >= 1.5
        ci_excl = t["ci_diff_low"] > 0 or t["ci_diff_high"] < 0
        consistent = t["pairs_same_direction"] >= 12
        tw = tval("win20_transitions_per_bird_min") if metric == "transitions_per_bird_min" else None
        win_holds = True
        if tw is not None:
            win_holds = (np.sign(tw["diff_24_minus_10"]) == np.sign(t["diff_24_minus_10"])) and (
                (tw["ci_diff_low"] > 0) or (tw["ci_diff_high"] < 0)
            )
        b_pass[metric] = bool(effect and ci_excl and consistent and win_holds)

    # G1-C: spatial structure exists (within-video position carries action information)
    # preregistered v2: median spatial MI >= 0.25 across 12 videos AND Eat & Drink top10 share >= 0.80 in >= 11/12 videos
    spatial_mi_median = float(v["spatial_mi"].median())
    n_eat_conc = int((v["eat_top10_share"] >= 0.80).sum())
    n_drink_conc = int((v["drink_top10_share"] >= 0.80).sum())
    c_pass = bool(spatial_mi_median >= 0.25 and n_eat_conc >= 11 and n_drink_conc >= 11)

    gate_pass = bool(any(a_pass.values()) and any(b_pass.values()) and c_pass)

    # write report
    lines = []
    lines.append("# Gate 1 (v2) 판정 보고서 — 시설 ROI 없이 행동·시간·공간 현상 확인\n")
    lines.append(f"- 생성일: 2026-12-28")
    lines.append(f"- 데이터: Big Broiler v1 Setup 1, 10/17/24일령 12개 영상; 유효 라벨만 사용 (공백/OOS/Video_Problem 제외)")
    lines.append(f"- {quality_note}; 제외된 손상 프레임 주석 행: " + ", ".join(
        f"{int(a)}일 {int(g['quality_bad_rows_excluded'].sum())}행" for a, g in v.groupby("age")
    ))
    lines.append(f"- 비교: 10일 vs 24일, 영상 cluster bootstrap {args.n_boot}회, seed {args.seed}")
    lines.append("- 프로토콜: RQ1 시설 근접성 축 제거(v2). Gate 1은 행동 유병률·시간 구조·공간 구조의 일령 차이로 대체.\n")
    lines.append("## 1. 일령별 요약 (영상 동일가중 평균 ± SD; 괄호는 pooled)\n")
    lines.append("| 지표 | 10일 | 17일 | 24일 |")
    lines.append("|---|---:|---:|---:|")
    summary_by_age = {int(r["age"]): r for _, r in age_summary.iterrows()}

    def fmt(metric: str, pooled: str | None = None, digits: int = 2) -> str:
        vals = []
        for age in [10, 17, 24]:
            r = summary_by_age[age]
            s = f"{r[f'{metric}_video_mean']:.{digits}f} ± {r[f'{metric}_video_sd']:.{digits}f}"
            if pooled:
                s += f" ({r[pooled]:.{digits}f})"
            vals.append(s)
        return " | ".join(vals)

    lines.append(f"| Eat 유병률 (%) | {fmt('eat_pct', 'eat_pct_pooled')} |")
    lines.append(f"| Drink 유병률 (%) | {fmt('drink_pct', 'drink_pct_pooled')} |")
    lines.append(f"| 고정 20s Eat 유병률 (%) | {fmt('win20_eat_pct')} |")
    lines.append(f"| 고정 20s Drink 유병률 (%) | {fmt('win20_drink_pct')} |")
    lines.append(f"| Eat 평균 segment 지속시간 (s) | {fmt('eat_seg_mean_sec', 'eat_seg_mean_sec_pooled')} |")
    lines.append(f"| Drink 평균 segment 지속시간 (s) | {fmt('drink_seg_mean_sec', 'drink_seg_mean_sec_pooled')} |")
    lines.append(f"| 행동 전환율 (개체-분당) | {fmt('transitions_per_bird_min', 'transitions_per_bird_min_pooled')} |")
    lines.append(f"| 고정 20s 전환율 (개체-분당) | {fmt('win20_transitions_per_bird_min')} |")
    lines.append(f"| BBox 폭×높이 (px) | " + " | ".join(
        f"{summary_by_age[a]['bbox_w_mean_px_video_mean']:.1f}×{summary_by_age[a]['bbox_h_mean_px_video_mean']:.1f}" for a in [10, 17, 24]
    ) + " |")
    lines.append(f"| 위치→행동 정규화 상호정보량 | {fmt('spatial_mi')} |")
    lines.append(f"| Eat 상위 10% 셀 점유율 | {fmt('eat_top10_share')} |")
    lines.append(f"| Drink 상위 10% 셀 점유율 | {fmt('drink_top10_share')} |")
    lines.append("")
    lines.append("## 2. 10일 vs 24일 대비 (영상 cluster bootstrap 95% CI)\n")
    lines.append("| 지표 | 10일 | 24일 | 차이(24−10) | CI | 비율(24/10) | CI(ratio) | 일관 영상쌍 |")
    lines.append("|---|---:|---:|---:|---|---:|---|---:|")
    for _, t in tests_df.iterrows():
        lines.append(
            f"| {t['metric']} | {t['mean_10']:.3f} | {t['mean_24']:.3f} | {t['diff_24_minus_10']:.3f} | "
            f"[{t['ci_diff_low']:.3f}, {t['ci_diff_high']:.3f}] | {t['ratio_24_over_10']:.3f} | "
            f"[{t['ci_ratio_low']:.3f}, {t['ci_ratio_high']:.3f}] | {int(t['pairs_same_direction'])}/{int(t['pairs_total'])} |"
        )
    lines.append("")
    lines.append("### Pooled 유병률 / OR (영상 cluster bootstrap)\n")
    lines.append("| 지표 | 10일 pooled % [CI] | 24일 pooled % [CI] | 차이 %p [CI] | OR(24 vs 10) [CI] |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, p in pooled_df.iterrows():
        lines.append(
            f"| {p['metric']} | {100*p['p10']:.2f} [{100*p['p10_ci_low']:.2f}, {100*p['p10_ci_high']:.2f}] | "
            f"{100*p['p24']:.2f} [{100*p['p24_ci_low']:.2f}, {100*p['p24_ci_high']:.2f}] | "
            f"{100*p['diff_24_minus_10']:.2f} [{100*p['ci_diff_low']:.2f}, {100*p['ci_diff_high']:.2f}] | "
            f"{p['odds_ratio_24_vs_10']:.2f} [{p['ci_or_low']:.2f}, {p['ci_or_high']:.2f}] |"
        )
    lines.append("")
    lines.append("## 3. 결측률 bounds (공백을 행동=0/1로 극단 대입, OOS/VP 제외 분모)\n")
    lines.append("| 일령 | 행동 | 유효 비율 % | 하한 % | 상한 % |")
    lines.append("|---|---|---:|---:|---:|")
    for _, b in bounds.iterrows():
        lines.append(
            f"| {int(b['age'])} | {b['action']} | {b['valid_pct_of_nonignore']:.2f} | "
            f"{b['lower_pct_blank_as_not_action']:.2f} | {b['upper_pct_blank_as_action']:.2f} |"
        )
    lines.append("")
    lines.append("## 4. Gate 1 v2 판정\n")
    lines.append("**사전 기준 (v2)**")
    lines.append("- **G1-A 행동 유병률**: Eat 또는 Drink에서 10 vs 24 |ΔP| ≥ 10%p 또는 OR ≥1.5/≤0.67, cluster bootstrap 95% CI가 0 제외(equal-video 차이 및 pooled 차이 모두), 16개 영상쌍 중 ≥12개 같은 방향, 고정 20초 창과 결측 bounds에서도 방향 유지.")
    lines.append("- **G1-B 시간 구조**: Eat/Drink 평균 segment 지속시간 비 ≥1.5 또는 전환율 비 ≥1.5/≤0.67, CI가 0 제외, ≥12/16 영상쌍 같은 방향, 전환율은 고정 20초 창에서도 유지.")
    lines.append("- **G1-C 공간 구조**: 12개 영상의 위치→행동 정규화 상호정보량 중앙값 ≥0.25, Eat·Drink 각각 상위 10% 셀 점유율 ≥0.80인 영상이 12개 중 ≥11개.")
    lines.append("- **판정**: G1-A(하나라도) AND G1-B(하나라도) AND G1-C 충족 시 Gate 1 통과 → RQ2 진행.\n")
    lines.append("**결과**")
    lines.append(f"- G1-A: Eat={a_pass['eat']}, Drink={a_pass['drink']} → {'통과' if any(a_pass.values()) else '실패'}")
    lines.append(f"- G1-B: " + ", ".join(f"{k}={v}" for k, v in b_pass.items()) + f" → {'통과' if any(b_pass.values()) else '실패'}")
    lines.append(f"- G1-C: spatial MI 중앙값={spatial_mi_median:.3f}, Eat top10≥0.80 {n_eat_conc}/12, Drink top10≥0.80 {n_drink_conc}/12 → {'통과' if c_pass else '실패'}")
    lines.append(f"\n**최종 판정: Gate 1 {'PASS — RQ2 진행' if gate_pass else 'FAIL — RQ2 보류'}**\n")
    lines.append("## 5. 해석 주의\n")
    lines.append("- 이 Gate 1은 시설 근접성 가설을 검증하지 않는다. v2에서 시설 ROI/근접성 축은 제거했다.")
    lines.append("- 위치→행동 상호정보량은 같은 영상 안에서 계산한 기술통계이며, 다른 영상으로의 일반화(E1)를 뜻하지 않는다.")
    lines.append("- 영상 수가 일령별 4개뿐이므로 bootstrap CI는 넓고, 결과는 Setup 1·12개 영상 범위로 제한한다.")
    (args.out_dir / "gate1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # console summary
    print(age_summary[["age", "eat_pct_video_mean", "drink_pct_video_mean", "transitions_per_bird_min_video_mean", "eat_seg_mean_sec_video_mean", "drink_seg_mean_sec_video_mean", "spatial_mi_video_mean"]].round(3).to_string(index=False))
    print("\nG1-A", a_pass, "G1-B", b_pass, "G1-C", c_pass, "=> GATE1", "PASS" if gate_pass else "FAIL")
    print(f"Wrote Gate 1 outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
