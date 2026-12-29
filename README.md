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

## ResNet-18 + GRU 전체 실험 (102개 영상)

저장소 루트에서 위 가상환경을 활성화한다. FFmpeg 5.1 이상과 ffprobe를 권장한다.
[공식 ZIP](https://github.com/decide-ugent/big-broiler-dataset#dataset-download)을 이미 풀었다면 압축 해제 단계는 생략한다.
`./data/dataset_manifest.csv`와 `./data/big-broiler/dataset_manifest.csv` 모두 지원한다.

```bash
mkdir -p ./data
unzip -n ./data/big-broiler_v1.zip -d ./data
python scripts/eval_resnet_gru.py --all --data-root ./data --check-only
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -u scripts/eval_resnet_gru.py --all --data-root ./data --workers 1 --batch-size 16 --require-cuda --epochs 50 --patience 7 --resume
```

- `--check-only`로 manifest의 ID 000~101, 25 fps, 영상과 주석 파일의 존재 및 크기, FFmpeg 도구를 점검한다. 영상 디코딩이나 학습은 수행하지 않는다.
- 본 실행은 영상 품질 검사, 유효 주석 125행 간격의 anchor 생성, ResNet-18 특징 추출, PCA, GRU 학습과 평가를 순서대로 실행한다. 별도의 subset 생성이나 combine 명령이 필요 없다.
- `--workers`는 전처리 프로세스 수다. GPU 하나에서는 1로 시작한다. `--batch-size`는 ResNet 특징 추출과 GRU 학습·평가에 적용한다. 기본값은 32이며 GPU 메모리가 부족하면 16으로 낮춘다. 배치 크기가 바뀌면 학습 결과도 달라질 수 있다.
- 동일 명령으로 재시작하면 완료된 영상의 특징 캐시를 재사용한다. GRU는 `--resume`을 붙이면 각 조건과 시드의 마지막 완료 epoch에서 이어 학습한다. 체크포인트가 없으면 새로 시작한다. 입력 또는 전처리를 변경했다면 `--rebuild`로 전체 모드의 캐시를 갱신한다.
- 전체 모드의 자체 영상 단위 분할은 학습 87개(000~048, 054~091), 검증 5개(049~053), 테스트 10개(092~101)다. [데이터 설명](https://decide.ugent.be/datasets/big-broiler/)의 수동 추적 CV 및 holdout 구분을 참고했다. 공식 TAS의 track 단위 분할과 다르다. 검증과 테스트는 Setup 2로 한정되며 일령별 LOVO 결과와 직접 비교할 수 없다.
- 각 anchor에서 3배 확장한 RGB 5프레임을 사용한다. 동결 ResNet-18, 학습 데이터로만 맞춘 PCA 128차원 및 표준화, GRU 64차원, 행동 7개 분류를 적용한다. 시간 순서 유지와 섞기를 동일한 세 가지 초기값으로 각각 최대 50 epoch 학습한다. 테스트 점수로 모델을 선택하지 않는다.
- 위 명령은 cu128 PyTorch와 FFmpeg가 준비된 uv 환경 기준이다. 일반 가상환경에서는 `uv run --no-sync python`을 `python`으로 바꾼다. `--require-cuda`는 CUDA가 없으면 전처리 전에 중단한다.
- 검증용 영상 5개의 anchor를 모아 6개 핵심 행동의 Macro-F1을 계산한다. 최고 점수를 7 epoch 연속 경신하지 못하면 중단한다. 동점은 먼저 학습한 모델을 유지한다. 각 조건에서 선택한 가중치를 복원한 뒤 테스트한다.
- 재개할 때 데이터와 배치 크기, 최대 epoch, patience를 유지한다. `--resume` 없이 실행하면 동일 폴더에 새 학습 기록을 쓴다. 기존 결과를 보존하려면 먼저 해당 폴더를 백업한다. 전처리 재생성 옵션 `--rebuild`와 재개 옵션은 동시에 사용할 수 없다.
- `analysis/all102/early_stop/ordered_20261228/` 등 조건·시드별 폴더에는 `history.csv`와 `curves.svg`(훈련·검증 가중 교차 엔트로피, 검증 Macro-F1), `best.pt`(선택된 GRU와 분류기), `last.pt`(재개용)가 저장된다. 공통 PCA와 표준화 파라미터는 상위 폴더의 `preprocessing.npz`에 저장한다.
- 기존 10 epoch 최종 모델과 비교할 때는 위 명령의 `--epochs 50 --patience 7 --resume`을 `--fixed-10`으로 대체한다. 이 모드는 체크포인트와 학습 곡선 없이 기존 학습 방식을 유지한다.
- 영상 목록은 `analysis/all102/splits.csv`에 저장한다. 결과 폴더는 기본 `analysis/all102/early_stop/`, 비교 모드 `analysis/all102/fixed10/`이다. `metrics.csv`는 조건·시드별 점수, `summary.csv`는 각 분할에서 anchor를 합산해 평가한 뒤 시드별 점수를 평균한 표, `predictions.parquet`는 개별 예측이다. 주 지표는 `macro_f1_6class`다.

기존 12개 영상의 GRU 실험은 아래 재현 명령에서 `combine_rq2_visual.py`까지 실행한 다음
`python scripts/eval_resnet_gru.py`로 실행한다. [12개 영상 결과](analysis/resnet_gru_report.md)는 전체 모드와 별개다.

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
