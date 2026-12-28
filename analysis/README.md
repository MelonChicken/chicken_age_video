# analysis/ — 분석 산출물

대상: `configs/primary_subset.json`의 12개 영상 (Setup 1, 10/17/24일령, 1920×1080, 25fps).  
원천: 로컬 `$DATA_ROOT/annotations/*.csv`의 `actions_ground`, bbox 좌표, `track`, `frame`.  
제외: `actions_ground` 공백, `Out_Of_Sight`, `Video_Problem`.

## 기본 주석 통계 (`primary_*.csv`)

| 파일 | 내용 |
|---|---|
| `primary_subset_manifest.csv` | 선별 12개 영상의 manifest 행 |
| `primary_video_summary.csv` | 영상별 행 수, track 수, 공백/OOS/VP 비율, BBox, 관찰 시간 |
| `primary_class_frames.csv` | 영상별·행동별 프레임 수 |
| `primary_class_segments.csv` | 영상별·행동별 segment 지속시간 통계 |
| `primary_transitions.csv` | 영상별 유효 전환 수와 개체-분당 전환율 |
| `primary_descriptive_by_age.csv` | 일령별 요약 |

생성: `python scripts/annotation_stats.py --data-root "$DATA_ROOT"`

## Gate 1 v2 (`gate1_*.csv`, `gate1_report.md`)

시설 ROI 없이 행동 유병률·시간 구조·공간 구조의 일령 차이를 확인하는 현상 점검.

| 파일 | 내용 |
|---|---|
| `gate1_report.md` | Gate 1 v2 기준·결과·판정 (2026-12-28: **PASS**) |
| `gate1_video_metrics.csv` | 영상별 유병률, 지속시간, 전환율, 고정 20초 창, BBox, 공간 집중도, spatial MI, 결측 bounds |
| `gate1_age_summary.csv` | 일령별 영상 동일가중 평균±SD 및 pooled 값 |
| `gate1_pooled_prevalence.csv` | pooled 유병률·차이·OR와 영상 cluster bootstrap 95% CI |
| `gate1_missingness_bounds.csv` | 공백을 행동 0/1로 극단 대입한 bounds |
| `spatial_probe_by_video.csv` | 공간 집중도 탐색용 중간표 |
| `preview_frames/` | 데이터·시설 확인용 대표 프레임/접촉표 |

생성: `python scripts/gate1_phenomenon.py --data-root "$DATA_ROOT"`

## 영상 품질 스캔 (`video_quality_*.csv`)

`scripts/video_quality_scan.py`: 1fps ffmpeg 샘플에서 Laplacian variance < 0.5×영상 중앙값을 손상으로 판정.

| 파일 | 내용 |
|---|---|
| `video_quality_scan.csv` | 영상별 손상 판정 요약 |
| `video_quality_bad_ranges.csv` | 손상 프레임 구간(25fps 기준 start/end)과 구간 내 주석 행 수 |
| `video_quality_frames.csv` | 1fps 샘플별 Laplacian variance·밝기 |

- 10·17일령 8개 영상 초반(대략 100–224프레임)에 3–4초 손상 구간, 24일령은 없음.
- Gate 1과 RQ2 anchor는 이 구간을 제외했다.

## RQ2 산출물 (완료, Gate 2 **FAIL**)

| 파일 | 내용 |
|---|---|
| `rq2_report.md` | RQ2 결과·단서 이득·**Gate 2 판정(FAIL)**·한계·후속 제안 |
| `rq2_anchors.parquet` | clean 유효 관찰 125행마다 추출한 anchor 20,515개 (10일 4,040 / 17일 6,446 / 24일 10,029) |
| `rq2_anchor_counts.csv` | 일령×라벨 anchor 수 |
| `rq2_tabular_features.npz` | E1(18차원)·E2(28차원) 특징 |
| `rq2_tabular_feature_meta.json` | E1/E2 차원·구성·nearest-row gap 통계 |
| `rq2_tabular_metrics_by_fold.csv` | E1/E2 × LOVO 12 fold + cross-age 6방향 지표 |
| `rq2_tabular_summary.csv` | E1/E2 일령별·프로토콜별 평균±SD |
| `rq2_tabular_predictions.parquet` | E1/E2 fold별 예측·확률 |
| `rq2_visual_cache/*.npz` | 영상별 E3–E6 ResNet-18 특징 캐시(재개용) |
| `rq2_visual_features.npz` | E3–E6 통합 특징 (E3/E4/E5 5프레임, E6 4쌍, 512차원, float16) |
| `rq2_visual_metrics_by_fold.csv` | E3–E8 × LOVO 12 fold + cross-age 6방향 지표 (PCA는 fold별 train 영상 프레임에만 적합) |
| `rq2_visual_summary.csv` | E3–E8 일령별·프로토콜별 평균±SD |
| `rq2_visual_predictions.parquet` | E3–E8 fold별 예측·확률 |
| `rq2_metrics_by_fold.csv` | E1–E8 통합 fold 지표 |
| `rq2_metrics_by_age_cue.csv` | 일령×cue 평균±SD + fold bootstrap 95% CI |
| `rq2_summary.csv` | 전체 cue × 프로토콜 × 그룹 요약 |
| `rq2_cue_gains_by_fold.csv` | paired cue 이득(fold별, 이득 = 앞 cue − 뒤 cue) |
| `rq2_cue_gain_age_contrasts.csv` | 24−10 이득 대조(부트스트랩 CI) |
| `rq2_gate2_gain_table.csv` | 10/17/24 이득·CI·24−10 대조·fold 일관성·엄격/완화 기준 충족 여부 |
| `rq2_gate2_ladder.csv` | 기준 2(E7>E8, E5>E4) 일령별 이득 CI·양 fold 수 |
| `rq2_gate2_summary.csv` | Gate 2 기준별 충족 여부 |

### RQ2 핵심 수치 (within-age LOVO 4 fold/일령 평균, 6-class macro-F1)

| cue | 10일 | 17일 | 24일 |
|---|---:|---:|---:|
| E1 위치 | 0.102 | 0.104 | 0.058 |
| E2 기하 | 0.192 | 0.163 | 0.118 |
| E3 context(masked) | 0.374 | 0.273 | 0.247 |
| E4 tight crop | 0.415 | 0.327 | 0.282 |
| E5 expanded crop | 0.389 | 0.312 | 0.265 |
| E6 optical flow | 0.399 | 0.350 | 0.304 |
| E7 RGB ordered | 0.351 | 0.343 | 0.288 |
| E8 RGB shuffled | 0.369 | 0.342 | 0.294 |

- `E7−E8`(시간 순서 이득): 10일 −0.018, 24일 −0.006 (CI 모두 0 포함). 24일령 balanced accuracy는 −0.024 [−0.044, −0.004]로 셔플이 유의하게 우세.
- `E5−E4`(맥락 이득): 10일 −0.026, 24일 −0.017 (CI 모두 0 포함).
- `E5−E3`: 10일 +0.015, 24일 +0.018 (CI 0 포함) — 미미.
- `E5−E1`: 10일 +0.287, 24일 +0.207; 24−10 = −0.080 [−0.171, −0.002] (완화 기준 유일 충족, 부호 반전 아님; balanced accuracy 대조는 유의하지 않음).

재현: `build_rq2_anchors.py` → `build_rq2_tabular.py` → `eval_rq2_tabular.py` → `extract_rq2_visual.py` → `combine_rq2_visual.py` → `eval_rq2_visual.py` → `rq2_summarize.py` → `rq2_gate2_report.py` (명령 예시는 루트 `README.md`).

## 제거된 항목

v1의 시설 ROI 기반 `P(Eat|NearFeeder)`, `P(Drink|NearDrinker)`, 근접 거리, 베이스라인 B1(근접 규칙)은
프로토콜 v2에서 폐기했다. 시설 ROI 파일은 생성하지 않는다.
