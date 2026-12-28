# chickenAge — Big Broiler Growth-Dependent Visual Cue Reliance

Big Broiler v1으로 성장(10/17/24일령)에 따라 행동 예측에 유용한 **시각적 단서(위치·기하·맥락·외형·움직임·시간 순서)**가
달라지는지 검증하는 실험 프로젝트. 시설 ROI·근접성 축은 v2에서 제거했다.

## 바로 보기

- **현행 실험 프로토콜(v2)**: [`docs/experiment_protocol_v2.md`](docs/experiment_protocol_v2.md)
- **Gate 1 판정 보고서**: [`analysis/gate1_report.md`](analysis/gate1_report.md)
- **RQ2 결과·Gate 2 판정 보고서**: [`analysis/rq2_report.md`](analysis/rq2_report.md)
- 1차 데이터 선별 기준: [`configs/primary_subset.json`](configs/primary_subset.json)
- 영상 분리 fold: [`configs/video_disjoint_folds.json`](configs/video_disjoint_folds.json)
- 기본 주석 통계: [`analysis/README.md`](analysis/README.md)
- (폐기) v1 초안: [`docs/experiment_protocol_v1.md`](docs/experiment_protocol_v1.md)

## Linux 서버 준비

Python 3.13 환경에서 확인한 패키지 버전을 사용한다. 서버의 PATH에 ffmpeg와 ffprobe가 필요하다.
GPU를 사용할 경우 서버 드라이버에 맞는 PyTorch와 torchvision을 먼저 설치한다.
첫 시각 특징 추출에는 ResNet18 IMAGENET1K_V1 가중치 다운로드 또는 기존 캐시가 필요하다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
export DATA_ROOT=/path/to/big-broiler
```

DATA_ROOT는 dataset_manifest.csv, annotations/, videos/가 있는 실제 경로로 바꾼다.
저장소에는 원본 데이터와 예측값, 특징 캐시를 포함하지 않는다.
기존 손상 구간 8개를 analysis/video_quality_bad_ranges.csv에 포함했다.
품질 검사를 다시 하려면 별도 폴더에 생성해 기존 구간과 비교한다.

```bash
python scripts/video_quality_scan.py --data-root "$DATA_ROOT" --out-dir analysis/rescan
```

## 재현 명령

저장소 루트에서 실행한다. 선별 단계에서 파일 24개가 모두 확인되고 RQ2 anchor가 20,515개인지 확인한다.
재실행하면 기존 보고서가 갱신되므로 비교에는 Git의 원본을 사용한다.

```bash
# 1) 선별 검증 + video-disjoint fold 생성
python scripts/select_primary_subset.py --data-root "$DATA_ROOT"

# 2) 주석 기반 기술통계 재생성
python scripts/annotation_stats.py --data-root "$DATA_ROOT"

# 3) Gate 1 v2 현상 확인 (행동 유병률·시간 구조·공간 구조)
python scripts/gate1_phenomenon.py --data-root "$DATA_ROOT"

# 4) RQ2 anchor·E1/E2·E3–E8 추출/평가·Gate 2 리포트
python scripts/build_rq2_anchors.py --data-root "$DATA_ROOT"
python scripts/build_rq2_tabular.py --data-root "$DATA_ROOT"
python scripts/eval_rq2_tabular.py --out-dir analysis
python scripts/extract_rq2_visual.py --data-root "$DATA_ROOT" --workers 2 --batch-size 64
python scripts/combine_rq2_visual.py
python scripts/eval_rq2_visual.py --pca-components 128 --C 1.0 --out-dir analysis
python scripts/rq2_summarize.py --out-dir analysis --n-boot 2000
python scripts/rq2_gate2_report.py --out-dir analysis --n-boot 5000
```

## 현재 상태

- 완료: 로컬 102개 영상·주석 확인, 12개 대상 선별·주석 통계 재현
- 완료: 프로토콜 v2 개정 — 시설 ROI/근접성 제거, RQ2 중심 재설계
- 완료: **Gate 1 PASS** (손상 프레임 마스크 적용 후에도 유지; `analysis/gate1_report.md`)
- 완료: 영상 품질 스캔 — 10·17일령 8개 영상 초반 3–4초 손상, 24일령 없음 (`analysis/video_quality_*.csv`)
- 완료: RQ2 anchor 20,515개, E1–E8 특징 추출·within-age LOVO(12 fold)·cross-age(6방향) 평가
- 완료: **Gate 2 FAIL** — 단서 이득의 일령 의존성·E7>E8/E5>E4 단서 사다리 모두 미충족 (`analysis/rq2_report.md`)
- 보류: RQ3(적응적 단서 선택) — Gate 2 미통과로 진행하지 않음

### RQ2 핵심 결과 (within-age LOVO, 6-class macro-F1)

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

- 시각 단서가 위치·기하보다 모든 일령에서 크게 우수하지만, 시각 단서 내부의 시간 순서 이득(E7−E8)과 맥락 이득(E5−E4)은 관찰되지 않음.
- 시각 단서 절대 성능은 일령이 오를수록 하락(E4·E6·E5 10→24일 약 −0.13~−0.10).
- 10일 vs 24일 이득 차이의 paired bootstrap CI가 0을 제외하는 조합은 E5−E1(macro-F1, −8.0%p)뿐이며, 이는 위치 단서 E1의 24일령 하락에 기인하고 balanced accuracy에서는 유의하지 않음.
- 상세 표·한계·후속 제안: [`analysis/rq2_report.md`](analysis/rq2_report.md)
