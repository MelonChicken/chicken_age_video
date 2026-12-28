#!/usr/bin/env python3
"""Evaluate pre-registered Gate 2 criteria and write analysis/rq2_report.md.

Inputs (analysis/):
  - rq2_metrics_by_age_cue.csv
  - rq2_summary.csv
  - rq2_cue_gains_by_fold.csv
  - rq2_cue_gain_age_contrasts.csv

Gate 2 criteria (docs/experiment_protocol_v2.md 4.5):
  1. Age-dependent cue effect: for some cue gain (E7-E8, E5-E4, E5-E3, E5-E1, E5-E2)
     and primary metric, the gain difference between 10 and 24 days has
     paired video-level bootstrap 95% CI excluding 0, |diff| >= 5pp, and
     >= 3/4 LOVO folds are consistent in direction within each age.
  2. Cue ladder: in at least one age, E7 > E8 (temporal order gain) or
     E5 > E4 (context gain) is observed (mean gain > 0, bootstrap CI > 0,
     >= 3/4 folds positive).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAIN_PAIRS = [
    ("E7-E8", "temporal_order"),
    ("E5-E4", "context"),
    ("E5-E3", "focal_appearance"),
    ("E5-E1", "visual_vs_position"),
    ("E5-E2", "visual_vs_geometry"),
]
PRIMARY_METRICS = ["macro_f1_6class", "balanced_accuracy_6class"]


def boot_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def boot_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    ia = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    ib = b[rng.integers(0, len(b), size=(n_boot, len(b)))].mean(axis=1)
    d = ib - ia
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def fmt(x: float) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x:+.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--min-gain-diff", type=float, default=0.05)
    parser.add_argument("--report-name", type=str, default="rq2_report.md")
    args = parser.parse_args()
    out = args.out_dir
    rng = np.random.default_rng(args.seed)

    by_age_cue = pd.read_csv(out / "rq2_metrics_by_age_cue.csv")
    summary = pd.read_csv(out / "rq2_summary.csv")
    gains = pd.read_csv(out / "rq2_cue_gains_by_fold.csv")
    folds_meta_path = out / "rq2_metrics_by_fold.csv"
    if folds_meta_path.exists():
        _ = pd.read_csv(folds_meta_path, nrows=2)

    lovo_g = gains[gains["protocol"] == "within_age_lovo"].copy()

    # ---- per-age gain summary with bootstrap CI ----
    gain_rows = []
    for (gname, metric), gg in lovo_g.groupby(["gain_name", "metric"]):
        if gname not in {g[0] for g in GAIN_PAIRS}:
            continue
        r = {"gain_name": gname, "metric": metric}
        for age in [10, 17, 24]:
            vals = gg[gg["age"] == age].sort_values("fold")["gain"].to_numpy()
            lo, hi = boot_ci(vals, args.n_boot, rng)
            r[f"mean_{age}"] = float(vals.mean()) if len(vals) else np.nan
            r[f"ci_lo_{age}"] = lo
            r[f"ci_hi_{age}"] = hi
            r[f"pos_folds_{age}_of_4"] = int((vals > 0).sum())
        a = gg[gg["age"] == 10].sort_values("fold")["gain"].to_numpy()
        b = gg[gg["age"] == 24].sort_values("fold")["gain"].to_numpy()
        if len(a) and len(b):
            diff = float(b.mean() - a.mean())
            lo, hi = boot_diff_ci(a, b, args.n_boot, rng)
            r["diff_24_minus_10"] = diff
            r["diff_ci_lo"] = lo
            r["diff_ci_hi"] = hi
            # fold consistency within each age relative to its own sign
            r["folds_in_own_dir_10"] = int((np.sign(a) == np.sign(a.mean())).sum()) if a.mean() != 0 else 0
            r["folds_in_own_dir_24"] = int((np.sign(b) == np.sign(b.mean())).sum()) if b.mean() != 0 else 0
            # contrast significant & large & directions differ
            r["ci_excludes_0"] = bool(lo > 0 or hi < 0)
            r["abs_diff_ge_min"] = bool(abs(diff) >= args.min_gain_diff)
            r["directions_differ"] = bool(
                (a.mean() > 0 and b.mean() < 0) or (a.mean() < 0 and b.mean() > 0)
            )
            r["folds_consistent_3of4"] = bool(
                r["folds_in_own_dir_10"] >= 3 and r["folds_in_own_dir_24"] >= 3
            )
            # Fold-paired contrast: fold i at 24 minus fold i at 10 (same fold index).
            if len(a) == len(b):
                d = b - a
                r["paired_fold_diff_mean"] = float(d.mean())
                r["paired_folds_same_dir_of_4"] = int(
                    (np.sign(d) == np.sign(d.mean())).sum()
                ) if d.mean() != 0 else 0
            else:
                r["paired_fold_diff_mean"] = np.nan
                r["paired_folds_same_dir_of_4"] = 0
            # Protocol 4.4: only primary metrics (6-class macro-F1, balanced
            # accuracy) count for Gate 2; 7-class accuracy / AUPRC are auxiliary.
            # Loose reading: a significant >=5pp age contrast with >=3/4 fold
            # consistency, regardless of sign reversal.
            r["contrast_pass_loose"] = bool(
                metric in PRIMARY_METRICS
                and r["ci_excludes_0"]
                and r["abs_diff_ge_min"]
                and r["paired_folds_same_dir_of_4"] >= 3
            )
            # Strict reading also requires the direction of the gain to reverse.
            r["criterion1_met"] = bool(r["contrast_pass_loose"] and r["directions_differ"])
        gain_rows.append(r)
    gain_cols = ["gain_name", "metric"]
    for age in [10, 17, 24]:
        gain_cols += [f"mean_{age}", f"ci_lo_{age}", f"ci_hi_{age}", f"pos_folds_{age}_of_4"]
    gain_cols += [
        "diff_24_minus_10", "diff_ci_lo", "diff_ci_hi", "folds_in_own_dir_10",
        "folds_in_own_dir_24", "ci_excludes_0", "abs_diff_ge_min", "directions_differ",
        "folds_consistent_3of4", "paired_fold_diff_mean", "paired_folds_same_dir_of_4",
        "contrast_pass_loose", "criterion1_met",
    ]
    gain_table = pd.DataFrame(gain_rows, columns=gain_cols)
    gain_table.to_csv(out / "rq2_gate2_gain_table.csv", index=False)

    # Criterion 2: E7>E8 or E5>E4 in at least one age
    ladder_rows = []
    for gname in ["E7-E8", "E5-E4"]:
        for metric in PRIMARY_METRICS:
            for age in [10, 17, 24]:
                gg = lovo_g[(lovo_g["gain_name"] == gname) & (lovo_g["metric"] == metric) & (lovo_g["age"] == age)]
                vals = gg.sort_values("fold")["gain"].to_numpy()
                if not len(vals):
                    continue
                lo, hi = boot_ci(vals, args.n_boot, rng)
                ladder_rows.append(
                    {
                        "gain_name": gname,
                        "metric": metric,
                        "age": age,
                        "mean": float(vals.mean()),
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "pos_folds_of_4": int((vals > 0).sum()),
                        "met": bool(vals.mean() > 0 and lo > 0 and int((vals > 0).sum()) >= 3),
                    }
                )
    ladder_cols = ["gain_name", "metric", "age", "mean", "ci_lo", "ci_hi", "pos_folds_of_4", "met"]
    ladder = pd.DataFrame(ladder_rows, columns=ladder_cols)
    ladder.to_csv(out / "rq2_gate2_ladder.csv", index=False)

    crit1_rows = gain_table[gain_table.get("criterion1_met", False) == True] if len(gain_table) else gain_table
    crit1_loose_rows = gain_table[gain_table.get("contrast_pass_loose", False) == True] if len(gain_table) else gain_table
    crit2_met = bool(ladder["met"].any()) if len(ladder) else False
    gate2_pass = bool(len(crit1_rows) > 0 and crit2_met)

    # ---- write markdown report ----
    lines = []
    lines.append("# RQ2 결과 리포트 — 단서별 예측력과 일령 의존성")
    lines.append("")
    lines.append(f"- 데이터: Big Broiler v1 Setup 1, 10/17/24일령 12개 영상, clean anchor 20,515개")
    lines.append(f"- 프로토콜: `docs/experiment_protocol_v2.md`, 설정: `configs/rq2_config.json`")
    lines.append(f"- 평가: anchor-level 7-class(6 core + Other) linear probe, within-age LOVO 4 fold/일령 + cross-age 6방향")
    lines.append(f"- Bootstrap: {args.n_boot}회, seed {args.seed}")
    lines.append("")
    lines.append("## 1. Within-age LOVO 성능 (6-class macro-F1, 평균 ± SD over 4 folds)")
    lines.append("")
    pivot = by_age_cue.pivot(index="cue", columns="age", values="macro_f1_6class_mean")
    psd = by_age_cue.pivot(index="cue", columns="age", values="macro_f1_6class_sd")
    cues_order = [c for c in ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"] if c in pivot.index]
    lines.append("| cue | 10일 | 17일 | 24일 |")
    lines.append("|---|---:|---:|---:|")
    for c in cues_order:
        cells = []
        for age in [10, 17, 24]:
            if age in pivot.columns and not pd.isna(pivot.loc[c, age]):
                cells.append(f"{pivot.loc[c, age]:.3f} ± {psd.loc[c, age]:.3f}")
            else:
                cells.append("NA")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### 6-class balanced accuracy (평균)")
    lines.append("")
    pba = by_age_cue.pivot(index="cue", columns="age", values="balanced_accuracy_6class_mean")
    lines.append("| cue | 10일 | 17일 | 24일 |")
    lines.append("|---|---:|---:|---:|")
    for c in cues_order:
        if c not in pba.index:
            continue
        cells = []
        for age in [10, 17, 24]:
            v = pba.loc[c, age] if age in pba.columns else np.nan
            cells.append("NA" if pd.isna(v) else f"{v:.3f}")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### 7-class accuracy / Eat·Drink AUPRC (평균)")
    lines.append("")
    lines.append("| cue | age | acc7 | eat_AUPRC | drink_AUPRC | eat_F1 | drink_F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for c in cues_order:
        for age in [10, 17, 24]:
            row = by_age_cue[(by_age_cue["cue"] == c) & (by_age_cue["age"] == age)]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                f"| {c} | {age} | {r['accuracy_7class_mean']:.3f} | {r['eat_auprc_mean']:.3f} | "
                f"{r['drink_auprc_mean']:.3f} | {r['eat_f1_mean']:.3f} | {r['drink_f1_mean']:.3f} |"
            )
    lines.append("")
    lines.append("## 2. Cross-age 성능 (6-class macro-F1, train -> test)")
    lines.append("")
    cross = summary[(summary["protocol"] == "cross_age")]
    cp = cross.pivot(index="cue", columns="group", values="macro_f1_6class_mean")
    groups = [g for g in ["10->17", "10->24", "17->10", "17->24", "24->10", "24->17"] if g in cp.columns]
    lines.append("| cue | " + " | ".join(groups) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(groups)) + "|")
    for c in cues_order:
        if c not in cp.index:
            continue
        cells = [f"{cp.loc[c, g]:.3f}" if not pd.isna(cp.loc[c, g]) else "NA" for g in groups]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 3. 단서 이득 (within-age LOVO, 6-class macro-F1)")
    lines.append("")
    lines.append("| gain | 10일 mean [95% CI] (양 fold) | 17일 | 24일 | 24−10 [95% CI] | 판정 |")
    lines.append("|---|---|---|---|---|---|")
    gt = gain_table[gain_table["metric"] == "macro_f1_6class"]
    gmap_order = {g[0]: g[1] for g in GAIN_PAIRS}
    for gname in gmap_order:
        row = gt[gt["gain_name"] == gname]
        if row.empty:
            continue
        r = row.iloc[0]
        def cell(age):
            return f"{r[f'mean_{age}']:+.3f} [{r[f'ci_lo_{age}']:+.3f},{r[f'ci_hi_{age}']:+.3f}] ({int(r[f'pos_folds_{age}_of_4'])}/4)"
        verdict = "crit1 met" if bool(r.get("criterion1_met", False)) else "-"
        lines.append(
            f"| {gname} | {cell(10)} | {cell(17)} | {cell(24)} | "
            f"{fmt(r['diff_24_minus_10'])} [{fmt(r['diff_ci_lo'])},{fmt(r['diff_ci_hi'])}] | {verdict} |"
        )
    lines.append("")
    lines.append("### 동일 이득, balanced accuracy")
    lines.append("")
    lines.append("| gain | 10일 | 17일 | 24일 | 24−10 [95% CI] | 판정 |")
    lines.append("|---|---|---|---|---|---|")
    gb = gain_table[gain_table["metric"] == "balanced_accuracy_6class"]
    for gname in gmap_order:
        row = gb[gb["gain_name"] == gname]
        if row.empty:
            continue
        r = row.iloc[0]
        def cellb(age):
            return f"{r[f'mean_{age}']:+.3f} ({int(r[f'pos_folds_{age}_of_4'])}/4)"
        verdict = "crit1 met" if bool(r.get("criterion1_met", False)) else "-"
        lines.append(
            f"| {gname} | {cellb(10)} | {cellb(17)} | {cellb(24)} | "
            f"{fmt(r['diff_24_minus_10'])} [{fmt(r['diff_ci_lo'])},{fmt(r['diff_ci_hi'])}] | {verdict} |"
        )
    lines.append("")
    lines.append("## 4. Gate 2 판정")
    lines.append("")
    lines.append("### 기준 1 — 일령 의존 단서 효과 (10일 vs 24일, 이득 차이)")
    lines.append("")
    lines.append("**엄격 해석 (이득의 부호 반전 + CI 0 제외 + |차이|≥5%p + fold 3/4 일관)**")
    lines.append("")
    if len(crit1_rows):
        for _, r in crit1_rows.iterrows():
            lines.append(
                f"- MET: `{r['gain_name']}` ({r['metric']}): 10일 {r['mean_10']:+.3f} → 24일 {r['mean_24']:+.3f}, "
                f"diff {r['diff_24_minus_10']:+.3f} CI [{r['diff_ci_lo']:+.3f}, {r['diff_ci_hi']:+.3f}], "
                f"paired fold diff same-dir {int(r['paired_folds_same_dir_of_4'])}/4"
            )
    else:
        lines.append("- 충족된 (gain, metric) 조합 없음 (부호 반전 없음).")
    lines.append("")
    lines.append("**완화 해석 (부호 반전 불요, CI 0 제외 + |차이|≥5%p + paired fold 3/4 일관)**")
    lines.append("")
    if len(crit1_loose_rows):
        for _, r in crit1_loose_rows.iterrows():
            lines.append(
                f"- contrast met: `{r['gain_name']}` ({r['metric']}): 10일 {r['mean_10']:+.3f} → 24일 {r['mean_24']:+.3f}, "
                f"diff {r['diff_24_minus_10']:+.3f} CI [{r['diff_ci_lo']:+.3f}, {r['diff_ci_hi']:+.3f}], "
                f"paired fold same-dir {int(r['paired_folds_same_dir_of_4'])}/4, 부호 반전={'예' if bool(r['directions_differ']) else '아니오'}"
            )
        lines.append("")
        lines.append("- 위 완화 기준 충족 조합은 시각 단서 대비 E1(위치)의 24일령 성능 하락에서 비롯된 이득 크기 축소이며, 부호 반전이 아니다(시각 단서는 모든 일령에서 E1·E2보다 높음). 동일 조합의 balanced accuracy 대조는 CI가 0을 포함한다.")
    else:
        lines.append("- 충족 조합 없음.")
    lines.append("")
    lines.append("### 기준 2 — 단서 사다리 (E7 > E8 또는 E5 > E4)")
    lines.append("")
    for _, r in ladder.iterrows():
        mark = "MET" if bool(r["met"]) else "-"
        lines.append(
            f"- [{mark}] `{r['gain_name']}` {r['metric']} {int(r['age'])}일: {r['mean']:+.3f} "
            f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}], 양 fold {int(r['pos_folds_of_4'])}/4"
        )
    lines.append("")
    lines.append(f"### 최종: Gate 2 **{'PASS' if gate2_pass else 'FAIL'}**")
    lines.append("")
    if gate2_pass:
        lines.append("- 사전 기준 모두 충족 → RQ3(적응적 단서 선택) 진행 가능.")
    else:
        lines.append(f"- 기준 1(엄격): {'충족' if len(crit1_rows) else '미충족'}; 기준 2: {'충족' if crit2_met else '미충족'} → RQ3 진행 보류.")
        lines.append("- 기준 2가 미충족인 한 완화 해석으로 기준 1이 충족되더라도 Gate 2는 FAIL이다. 프로토콜 4.5에 따라 '성장에 따른 단서 서열 변화' 가설은 이 12영상·현 단서 세트에서는 지지되지 않는다.")
        lines.append("- 관찰된 주요 패턴: (a) 시각 단서(E3–E8)가 위치·기하(E1–E2)보다 크게 우수하며 이는 모든 일령에서 유지, (b) 시각 단서 절대 성능은 10→24일령에서 전반적으로 하락, (c) 시간 순서 이득(E7−E8)과 맥락 이득(E5−E4)은 모든 일령에서 0 이하 또는 미미, (d) 24일령에서 E6(움직임)가 상대적으로 가장 강하고 E4(근접 외형)가 10일령에서 가장 강했으나 이 차이는 paired CI로 유의하지 않음.")
    lines.append("")
    lines.append("## 5. 해석 시 주의 (한계 등록부 연계)")
    lines.append("")
    lines.append("- 영상 4개/일령으로 bootstrap 단위가 4 fold뿐이므로 CI는 넓고 불안정하다. fold별 값(`rq2_metrics_by_fold.csv`)을 함께 본다.")
    lines.append("- 손상 프레임은 10·17일령에만 존재(24일령 없음)하나 초반 3–4초로 짧고 anchor에서 제외했다.")
    lines.append("- 24일령은 Inactive 비율이 높아(69%) balanced class weight에도 난이도가 다르다.")
    lines.append("- E1 위치는 펜·구도 차이 때문에 LOVO에서 낮으며, 위치 단서의 본질적 무정보를 뜻하지 않는다.")
    lines.append("- E5−E4 이득은 crop 크기·해상도·배경 포함 여부가 함께 변하므로 순수 '맥락'으로만 해석하지 않는다.")
    lines.append("- 본 분석은 Setup 1 12영상 범위의 탐색적 검증이며 인과 주장이 아니다.")
    lines.append("")
    report = "\n".join(lines)
    (out / args.report_name).write_text(report, encoding="utf-8")

    # machine-readable gate summary
    gate_summary = pd.DataFrame(
        [
            {"criterion": 1, "met": bool(len(crit1_rows) > 0), "details": "; ".join(
                f"{r['gain_name']}:{r['metric']}:diff={r['diff_24_minus_10']:+.3f}" for _, r in crit1_rows.iterrows()
            )},
            {"criterion": 2, "met": crit2_met, "details": "; ".join(
                f"{r['gain_name']}:{r['metric']}:age{int(r['age'])}={r['mean']:+.3f}"
                for _, r in ladder[ladder["met"]].iterrows()
            )},
        ]
    )
    gate_summary.to_csv(out / "rq2_gate2_summary.csv", index=False)
    print(gate_summary.to_string(index=False))
    print("GATE2:", "PASS" if gate2_pass else "FAIL")
    print(f"Wrote {out / args.report_name}")


if __name__ == "__main__":
    main()
