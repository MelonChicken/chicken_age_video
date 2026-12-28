# Big Broiler 성장별 시각적 단서 의존성 실험 프로토콜 v2

**가제**: *Growth-Dependent Visual Cue Reliance in Broiler Behavior Recognition*

- 작성일: 2026-12-28
- 상태: v2 (v1의 시설 ROI·근접성 축 제거, RQ2 중심 재설계)
- 데이터: Big Broiler v1, **Setup 1의 10·17·24일령 12개 영상** (일령별 4개, 1920×1080, 25fps)
- 범위: **Gate 1 현상 확인(완료)** → **RQ2 단서별 예측력 비교**. RQ3는 Gate 2 통과 후.

---

## 0. v1에서 바뀐 점

| 항목 | v1 | v2 |
|---|---|---|
| 시설 ROI | 급이기·급수기 polygon 수동 주석 | **하지 않음** (`rois/` 절차 폐기) |
| 시설 근접성 | RQ1의 주 변수 (`P(Eat\|NearFeeder)` 등) | **축 제거** |
| RQ1 | 근접성–행동 조건부 확률 | **현상 확인 Gate 1**: 행동 유병률·시간 구조·공간 구조의 일령 차이 |
| RQ2 | Gate 1 통과 후 시각 단서 비교 | **중심 실험**: 위치·기하·맥락·외형·움직임·시간 순서 단서의 예측력이 일령에 따라 달라지는가 |
| Gate 1 | 근접 조건부 확률 기준 | 행동 유병률(G1-A) + 시간 구조(G1-B) + 공간 구조(G1-C) 기준 |

**시설 근접성을 폐기한 이유**

1. Big Broiler v1에는 시설 ROI가 없고, 12개 영상 수동 polygon 주석은 v2에서 생략하기로 결정했다.
2. 행동 라벨(Eat/Drink)에서 시설 위치를 역추정하면 "시설 근접"과 "섭식·음수"가 순환 정의가 된다.
3. 따라서 "시설 근접성의 예측력 변화"는 이 데이터에서 주장하지 않는다. 대신 **위치·기하·맥락·움직임·시간 순서 단서의 예측력이 성장에 따라 달라지는가**를 검증한다.

v1 문서는 이력 보존용으로 남겨 두며, 실행 기준은 이 v2 문서다.

---

## 1. 확인된 데이터 사실

### 1.1 Release와 1차 데이터

- 로컬 경로: `$DATA_ROOT` (manifest 1개, annotations CSV 102개, videos MP4 102개, 약 33GB).
- 1차 데이터: `configs/primary_subset.json`의 12개 stem, 일령별 4개.
  - 10일: `029_1_10_1920_299_0_01`, `031_1_10_1920_255_0_01`, `035_1_10_1920_203_0_01`, `037_1_10_1920_157_0_01`
  - 17일: `028_1_17_1920_093_0_01`, `030_1_17_1920_195_0_01`, `039_1_17_1920_176_0_01`, `047_1_17_1920_128_0_01`
  - 24일: `032_1_24_1920_162_0_05`, `033_1_24_1920_149_0_05`, `036_1_24_1920_209_0_05`, `038_1_24_1920_141_0_05`
- 제외: 26·29일령(2688×1520 해상도 변화), Setup 2/3, 주석자 3인 IAA holdout `092–101`, unlabelled 223편.
- `postures_ground`는 대상 12개 영상에서 사실상 비어 있어(최대 15%, 값은 `Locomotion`뿐) 사용하지 않는다.
- `actions_ground`만 사용한다. 공백·`Out_Of_Sight`·`Video_Problem`은 유효하지 않은 프레임으로 제외.

### 1.2 로컬 주석에서 확인한 기본 통계

`scripts/annotation_stats.py` 재실행 결과(이전 원격 스트리밍 결과와 일치):

| 항목 | 10일 | 17일 | 24일 |
|---|---:|---:|---:|
| 영상 수 | 4 | 4 | 4 |
| track 수 | 914 | 592 | 661 |
| annotation rows | 574,701 | 905,902 | 1,422,917 |
| 유효 관찰 비율 | 78.84% | 85.25% | 85.43% |
| 공백 비율 | 17.92% | 6.46% | 6.09% |
| `Out_Of_Sight` 비율 | 3.05% | 8.00% | 7.87% |
| `Video_Problem` 비율 | 0.19% | 0.29% | 0.61% |
| 개체당 평균 관찰 시간 | 25.03 s | 62.61 s | 87.29 s |
| BBox 평균 폭×높이 (px) | 40.6×38.1 | 47.3×43.1 | 54.4×51.6 |
| Eat 비율 (유효 프레임) | 16.72% | 9.32% | 6.80% |
| Drink 비율 (유효 프레임) | 13.42% | 4.38% | 2.03% |
| 평균 segment 지속시간 | 7.42 s | 18.12 s | 25.28 s |
| Eat 평균 segment 지속시간 | 11.18 s | 26.90 s | 26.44 s |
| Drink 평균 segment 지속시간 | 13.90 s | 16.71 s | 19.39 s |
| 전환율 (개체-분당) | 5.29 | 2.24 | 1.63 |

- 기본 canonical split `TAS_*_v1.json`은 track-ID 무작위 분할이므로 **사용 금지**. 영상 단위 분리만 사용한다.
- **손상 프레임 품질 스캔 완료** (`scripts/video_quality_scan.py`): 1fps 샘플에서 Laplacian variance < 0.5×영상 중앙값을 손상으로 판정.
  - 10·17일령 8개 영상 모두 초반부에 3–4초 손상 구간 존재: 10일 `[100,199]`(037은 `[100,174]`), 17일 `[125,199]`(028은 `[125,224]`).
  - 24일령 4개 영상은 손상 구간 없음. 영향 주석 행은 영상당 0–194행(0–0.11%).
  - 손상 구간은 Gate 1과 RQ2 anchor 선택에서 제외했다. 이는 일령과 품질이 완전히 교차되지 않는 교란(손상은 10·17일령에만 존재)이므로 RQ2 결과표에 명시한다.
- `039_1_17_1920_176_0_01` 주석에는 인코딩된 영상 범위(프레임 0–7444) 밖의 프레임 7445 행 41개가 존재한다. `frame >= 영상 프레임 수`인 주석 행은 anchor·tabular·visual 조회에서 모두 제외했다(anchor 수 변동 없음: 20,515개 유지).

---

## 2. 조작적 정의

### 2.1 라벨과 유효 프레임

- 유효 프레임: `actions_ground`가 공백이 아니고 `Out_Of_Sight`, `Video_Problem`이 아닌 프레임.
- 6개 핵심 클래스: `Eat, Drink, Inactive, Locomotion, Explor_Forag, Preening`.
- 기타 유효 행동은 `Other`로 묶는다. 프레임 지표는 6-class(Other 제외)와 7-class(Other 포함)를 함께 본다.
- `Drink`는 실제 물 섭취량이 아니라 주석 정의상 음수기 접촉 시도/접촉 행동이다.
- 자세(`postures_ground`)는 사용하지 않는다.

### 2.2 Segment와 전환

- 개체 track을 `frame` 오름차순 정렬.
- 유효하지 않은 프레임, frame 간격 ≠ 1, 행동 변경 시 새 segment.
- 전환율 = 인접한 두 유효 프레임의 행동이 다르고 frame 간격이 1인 경우의 수 / 유효 관찰 개체-분.
- 평균 지속시간은 유효 segment 길이(초)의 평균. 개체별 관찰 시간 차이를 보정하기 위해 **고정 20초 창(첫 관찰 시점부터 20초)**과 개체-분 정규화를 민감도로 함께 본다.

### 2.3 공간 구조 (ROI 없음)

시설 ROI 없이 주석 좌표만으로 계산하는 기술통계:

- bbox 중심 `(cx, cy)` 정규화 좌표를 32×18 격자에 배치.
- `normalized spatial entropy = H / log2(576)` (낮을수록 집중).
- `top10_share` = 상위 10% 셀(58개)이 차지하는 프레임 비율.
- `spatial_mi` = 16×9 격자 위치와 7-class 행동 사이의 정규화 상호정보량 `I(position; action) / H(action)`.
  - **같은 영상 안의 기술통계**이며, 다른 영상으로의 일반화나 인과효과를 뜻하지 않는다. 시설 효과와 펜 구도 효과를 분리하지 못한다.

---

## 3. Gate 1 — 현상 확인 (모델 학습 없음)

실행: `python scripts/gate1_phenomenon.py --data-root "$DATA_ROOT"`  
산출물: `analysis/gate1_report.md`, `gate1_video_metrics.csv`, `gate1_age_summary.csv`, `gate1_gate_tests.csv`(내부 계산), `gate1_pooled_prevalence.csv`, `gate1_missingness_bounds.csv`.

### 3.1 사전 기준

- **G1-A 행동 유병률**: Eat 또는 Drink에서 10일 vs 24일
  - `|ΔP| ≥ 10%p` 또는 `OR ≥ 1.5 / ≤ 0.67`,
  - 영상 cluster bootstrap 95% CI가 0을 제외(equal-video 차이 및 pooled 차이 모두),
  - 16개 영상쌍(10일 4 × 24일 4) 중 ≥ 12개 같은 방향,
  - 고정 20초 창과 결측 bounds(공백을 행동 0/1로 극단 대입)에서도 방향 유지.
- **G1-B 시간 구조**: Eat/Drink 평균 segment 지속시간 비 ≥ 1.5 또는 전환율 비 ≥ 1.5/≤ 0.67, CI가 null 제외, ≥ 12/16 영상쌍 같은 방향, 전환율은 고정 20초 창에서도 유지.
- **G1-C 공간 구조**: 위치→행동 정규화 상호정보량 12개 영상 중앙값 ≥ 0.25, Eat·Drink 각각 상위 10% 셀 점유율 ≥ 0.80인 영상이 12개 중 ≥ 11개.
- 판정: **G1-A(하나라도) AND G1-B(하나라도) AND G1-C** → Gate 1 통과, RQ2 진행.

### 3.2 결과 요약 (2026-12-28)

- **G1-A 통과**: Eat 10일 17.46% → 24일 6.78% (동일가중, Δ=-10.68%p, 95% CI [-16.97, -3.54], 14/16쌍; pooled OR 0.36 [0.17, 0.82]); Drink 13.92% → 2.05% (Δ=-11.87%p, CI [-15.62, -8.03], 16/16쌍; pooled OR 0.13 [0.07, 0.22]). 고정 20초 창과 결측 bounds에서도 방향 유지.
- **G1-B 통과**: Eat 평균 지속시간 10.73s → 25.17s (비 2.35, CI [1.72, 3.18], 16/16쌍); 전환율 5.29 → 1.63회/개체-분 (비 0.31, CI [0.26, 0.37], 고정 20초 창 6.08 → 2.34). Drink 지속시간 비 1.46으로 단독 기준은 미달.
- **G1-C 통과**: spatial MI 중앙값 0.445, Eat/Drink top10≥0.80이 각각 12/12 영상.
- **최종 판정: PASS — RQ2 진행.**

주의: Gate 1은 시설 근접성 가설을 검증하지 않는다. 또한 위치→행동 상호정보량은 같은 영상 내 기술통계이므로, 다른 영상·일령으로의 일반화는 RQ2에서 검증한다.

---

## 4. RQ2 — 성장에 따른 시각적 단서별 예측력

**질문**: 행동을 예측할 때 어떤 단서(절대 위치, 개체 기하, 주변 맥락, 외형, 움직임, 시간 순서)가 유용한지, 그리고 그 유용성이 일령에 따라 달라지는가?

### 4.1 분할 (고정)

`configs/video_disjoint_folds.json`:

- **within_age_lovo**: 일령별 4-fold leave-one-video-out (train 3 영상 / test 1 영상). 주 평가.
- **cross_age**: 6방향(10→17, 17→10, 10→24, 24→10, 17→24, 24→17): train = 출발 일령 4개, test = 도착 일령 4개. 파일럿 일반화.
- 같은 영상의 다른 track을 train/test에 나누는 split, canonical track-ID split은 금지.

### 4.2 Anchor 샘플

- 대상: 유효 라벨이 있는 `(stem, track)`.
- 손상 프레임 구간을 제외한 **clean 유효 관찰 행을 frame 순으로 정렬**한 뒤, 125번째 행마다(0, 125, 250, …) anchor 추출.
  - 5초 관찰 간격에 해당하며, 개체별 관찰 시간 차이의 영향을 줄인다.
  - 총 **20,515개 anchor** (10일 4,040 / 17일 6,446 / 24일 10,029). 24일령 anchor가 많은 것은 track 수·관찰 시간이 길기 때문이며, 평가는 영상·fold 단위로 한다.
  - 클래스 분포: Eat 1,989 / Drink 1,029 / Inactive 11,932 / Locomotion 1,248 / Explor_Forag 2,591 / Preening 1,304 / Other 422.
- anchor 라벨: anchor 프레임의 7-class(6 core + Other).
- **1초 문맥 창**: anchor frame 기준 offset `{-10, -5, 0, +5, +10}` (5fps 5프레임, 25fps 기준 ±0.4초). 각 offset의 bbox는 같은 track의 clean 주석 행 중 목표 프레임과 가장 가까운 행(허용 오차 15프레임, 실제 최대 10프레임)에서 가져오고, 영상 경계 밖은 edge-replicate로 채운다.
- 주 평가지표는 anchor-level 프레임 분류. 1초 간격 dense anchor(약 98,560개)를 이용한 segment 지표는 보조 단계로 한다.

### 4.3 단서(cue) 정의

모든 cue는 동일 anchor·동일 fold·동일 linear probe 계열로 평가한다.

| ID | 단서 | 입력 | 인코더 / 분류기 | 목적 |
|---|---|---|---|---|
| E1 | Position-only | 5프레임의 `(cx/W, cy/H)`, 프레임 간 이동량 | 표준화 + linear probe | 절대 위치 정보 |
| E2 | Geometry-only | 5프레임의 `(w/W, h/H, w/h, area/(W·H))` | 표준화 + linear probe | 개체 크기·형태 |
| E3 | Context-only | focal bbox를 **검게 마스킹**한 3× 확장 crop 5프레임(RGB) | ImageNet ResNet-18 동결, 프레임 특징 평균 + linear probe | 주변 시설·환경 맥락 (focal-masked context) |
| E4 | Tight crop | focal bbox 1.2× crop 5프레임(RGB) | ResNet-18 동결, 평균 + linear probe | 외형 중심 |
| E5 | Expanded crop | focal bbox 3× crop 5프레임(RGB) | ResNet-18 동결, 평균 + linear probe | 외형 + 주변 맥락 |
| E6 | Optical flow | E5 crop 5프레임의 인접 프레임 Farneback flow (magnitude/direction) | flow를 3ch 영상으로 만든 뒤 ResNet-18 동결, 평균 + linear probe | 움직임 정보 |
| E7 | RGB video | E5 crop 5프레임 RGB 특징을 순서대로 이어 붙임(5×512) | linear probe | 시간 순서 포함 영상 정보 |
| E8 | Shuffled video | E7과 동일 특징을 anchor마다 무작위로 순서를 섞음 | E7과 동일 linear probe | 시간 순서 정보의 가치 |

- E7 vs E8: **동일 입력·동일 모델**에서 프레임 순서만 파괴하는 비교. E8은 학습·평가 모두에서 anchor별 무작위 순열을 적용해 순서 정보를 제거한다.
- **시각 단서 공통 처리**: ImageNet 사전학습 ResNet-18을 동결하고 224×224 crop에서 512차원 특징을 추출. Fold별 **train 영상 프레임에만** PCA(128차원, randomized SVD, seed 고정)를 적합해 차원을 축소한 뒤,
  - E3/E4/E5/E6: 5프레임(flow는 4쌍) PCA 특징의 시간 평균 → linear probe
  - E7: E5의 5프레임 PCA 특징을 순서대로 이어 붙임(5×128=640) → linear probe
  - E8: E7과 동일하나 각 anchor에서 5프레임을 무작위 순열로 섞어 이어 붙임(640) → linear probe
- E3/E4/E5 모두 같은 동결 backbone과 평균 풀링을 사용해 단서 차이를 비교한다.
- E5 crop은 `cv2.warpAffine`으로 원본 1920×1080 프레임에서 직접 224×224로 리샘플링한다(경계는 replicate).
- E3 context mask는 3× 확장 crop 안에서 focal bbox에 대응하는 영역을 검정으로 채운다.
- 딥 backbone은 미세조정하지 않는다. 미세조정·from-scratch 학습은 12개 영상 규모에서 불안정하므로 주 분석에서 제외한다.
- E6 flow는 3× 확장 crop의 112×112 grayscale에서 Farneback(`pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2`)으로 인접 프레임 4쌍의 flow를 계산하고, `(magnitude, u, v)`를 각각 5px/frame 기준으로 [0,1] 정규화한 3ch 영상을 224×224로 확대해 ResNet-18에 입력한다.
- 세부 설정은 `configs/rq2_config.json`에 고정한다.

### 4.4 지표

**주 지표 (anchor-level, 모든 cue 공통)**

- 6-class macro-F1 (Other 제외), balanced accuracy.
- 7-class accuracy (Other 포함) 보조.
- Per-class F1/AP, `Eat`/`Drink` AUPRC.
- 영상 cluster bootstrap 95% CI 및 fold별 paired 차이.

**일령 의존성 분석**

- 일령 × cue 성능표 (within-age LOVO 평균±SD, fold별 값).
- 단서 이득: `E7−E8`(시간 순서), `E5−E4`(맥락), `E5−E3`(focal 외형), `E5−E1/E2`(시각 정보 대 위치/기하).
- `Age × cue` 상호작용: 10일 vs 24일에서 cue 이득 차이. paired video-fold bootstrap CI.

**보조 지표 (segment/temporal, 추후 단계)**

- 1초 간격 dense anchor 예측으로 track별 segment 재구성.
- Segmental F1@{0.10,0.25,0.50}, Edit score, Boundary MAE, Duration Error, Event Count Error.
- 우선 E1/E2/E3/E4/E5/E7/E8의 예측을 저장한 뒤 동일 규칙으로 계산한다.

### 4.5 Gate 2 (사전 기준)

다음 **모두** 충족하면 RQ3(적응적 단서 선택)로 진행한다.

1. **일령 의존 단서 효과**: 10일 vs 24일에서 cue 이득(예: E7−E8 또는 E5−E4)의 방향/크기가 달라지고, paired video-level bootstrap 95% CI가 0을 제외하며, 효과 크기 ≥ 5%p, LOVO 4 fold 중 ≥ 3 fold에서 같은 방향.
2. **단서 사다리**: 한 일령 이상에서 E7 > E8(시간 순서 이득) 또는 E5 > E4(맥락 이득)가 관찰됨.

모든 단서의 성능 서열이 일령별로 동일하면 "성장에 따른 단서 의존성 변화" 가설은 폐기한다.

---

## 5. 교란·한계 등록부

| # | 교란/한계 | 근거 | 대응 |
|---|---|---|---|
| 1 | 일령별 영상 4개뿐 | manifest | 영상 cluster bootstrap, fold별 표시, Setup 1·12영상 범위로 일반화 제한 |
| 2 | 개체 관찰 시간 차이 | 25.0 / 62.6 / 87.3 s | anchor를 유효 관찰 125행마다 추출, 전환율 개체-분 정규화, 고정 20초 창 |
| 3 | 라벨 공백 차이 | 17.9 / 6.5 / 6.1% | 유효 프레임만 사용, 결측 bounds(Gate 1), RQ2에서도 blank 비율 보고 |
| 4 | Out_Of_Sight 차이 | 3.1 / 8.0 / 7.9% | 분모 제외, 영상별 가시성 점검 |
| 5 | 자세 라벨 결측 | 최대 15%, `Locomotion`뿐 | 자세 분석 제외 |
| 6 | BBox 크기 성장 | 40→54px | E2 기하 단서로 명시, E4/E5 crop은 bbox 정규화로 크기 영향 일부 제거, 크기 보정 민감도 |
| 7 | 해상도·setup 변화 | 26/29일 2688×1520, Setup 2 | 1차 제외, 외부 테스트로 분리 |
| 8 | 시설 ROI 없음 | release에 없음, v2에서 수동 주석 생략 | 근접성 가설 폐기; 위치 단서는 E1로만 평가, 시설 인과효과 주장 금지 |
| 9 | 주석자 1명 | 비-holdout 12영상 | holdout 092–101 IAA는 별도 동결, 자체 IAA 없음 |
| 10 | 단일 라벨 | CSV 1프레임 1행동 | 행동×자세 조합 분석 안 함 |
| 11 | 펜·카메라 구도 차이 | 영상별 다른 펜 | E1 위치 성능은 within-age LOVO에서도 펜 일반화 한계로 해석; E4/E5 crop은 정규화된 국소 맥락 |
| 12 | 손상 프레임 | 일부 영상 초반 블러 | 품질 스캔 후 제외/플래그, 민감도 |
| 13 | `Drink`는 섭취량 아님 | ethogram 접촉 정의 | 행동 라벨로만 해석 |
| 14 | anchor 불균형 | 24일 anchor 수 최다 | class weight, 영상·track 균등 가중 보조, macro-F1 중심 |

---

## 6. 실행 체크리스트 및 현재 상태

### Phase 0 — 데이터·품질 (완료)
- [x] 로컬 데이터 102개 영상·주석 확인, 12개 대상 선별 (`select_primary_subset.py`)
- [x] 주석 기반 기술통계 재현 (`annotation_stats.py`)
- [x] 12개 영상 손상 프레임 스캔 (`video_quality_scan.py`) → `analysis/video_quality_*.csv`
- [x] v1 시설 ROI 절차 폐기 문서화

### Phase 1 — Gate 1 현상 확인 (완료)
- [x] `gate1_phenomenon.py` 실행, 공간 집중도·상호정보량 포함
- [x] `analysis/gate1_report.md` 작성: **PASS**
- [x] 손상 프레임 마스크 적용 Gate 1 재실행: **PASS 유지** (영상당 0–194행 제외)

### Phase 2 — RQ2 (완료 — Gate 2 FAIL)
- [x] `configs/rq2_config.json` 고정
- [x] `scripts/build_rq2_anchors.py` → `analysis/rq2_anchors.parquet` (20,515 anchors)
- [x] E1/E2 feature 생성 (`build_rq2_tabular.py`) 및 LOVO/cross-age linear probe 평가 (`eval_rq2_tabular.py`)
- [x] E3/E4/E5/E6 crop 추출 + ResNet-18 feature 캐시 (`extract_rq2_visual.py` → `combine_rq2_visual.py`)
  - 구현 QA: ffmpeg `select` 프레임이 `-ss` 시크 프레임과 픽셀 단위 일치(mean abs diff 0) 확인; crop은 `cv2.warpAffine(..., WARP_INVERSE_MAP)`으로 수정(초기 캐시는 역매핑 누락으로 잘못된 영역을 샘플링하여 삭제 후 재추출); 10일 037 영상 crop 육안 검증(초점 개체·맥락·mask 정렬 정상).
- [x] E7/E8 순서/셔플 비교 (`eval_rq2_visual.py`)
- [x] `analysis/rq2_metrics_by_age_cue.csv`, `rq2_summary.csv` (`rq2_summarize.py`)
- [x] **Gate 2 판정**: **FAIL** (`analysis/rq2_report.md`, `rq2_gate2_summary.csv`)

### RQ2 최종 결과 — within-age LOVO 4 fold/일령 평균, 6-class macro-F1 (± SD)

| cue | 10일 | 17일 | 24일 | 24−10 |
|---|---:|---:|---:|---:|
| E1 위치 | 0.102 ± 0.018 | 0.104 ± 0.020 | 0.058 ± 0.062 | −0.044 |
| E2 기하 | 0.192 ± 0.027 | 0.163 ± 0.022 | 0.118 ± 0.040 | −0.074 |
| E3 context(masked) | 0.374 ± 0.064 | 0.273 ± 0.078 | 0.247 ± 0.034 | −0.127 |
| E4 tight crop | 0.415 ± 0.059 | 0.327 ± 0.066 | 0.282 ± 0.036 | −0.133 |
| E5 expanded crop | 0.389 ± 0.086 | 0.312 ± 0.067 | 0.265 ± 0.008 | −0.124 |
| E6 optical flow | 0.399 ± 0.050 | 0.350 ± 0.030 | 0.304 ± 0.022 | −0.095 |
| E7 RGB ordered | 0.351 ± 0.066 | 0.343 ± 0.055 | 0.288 ± 0.022 | −0.063 |
| E8 RGB shuffled | 0.369 ± 0.091 | 0.342 ± 0.053 | 0.294 ± 0.028 | −0.075 |

- balanced accuracy(6-class)도 같은 서열: 시각 단서 0.32–0.43, E2 0.16–0.23, E1 0.09–0.20.
- cross-age(6방향)에서도 시각 단서(E3–E8) > E2 > E1; E6 flow가 대체로 가장 높음(0.31–0.36).
- **단서 이득(이득 = 앞 cue − 뒤 cue, macro-F1, 10일/24일)**:
  - `E7−E8`(시간 순서): −0.018 / −0.006 (CI 모두 0 포함) → 순서 이득 없음. 24일령 balanced accuracy에서는 −0.024 [−0.044, −0.004]로 셔플(E8)이 오히려 유의하게 높음.
  - `E5−E4`(맥락): −0.026 / −0.017 (CI 모두 0 포함) → 맥락 확장 이득 없음.
  - `E5−E3`(focal 외형): +0.015 / +0.018 (CI 0 포함) → 미미.
  - `E5−E1`(시각 vs 위치): +0.287 / +0.207; 24−10 = −0.080 [−0.171, −0.002] (paired fold 3/4 같은 방향). 단 balanced accuracy 대조는 −0.015 [−0.111, +0.075]로 유의하지 않음.
- **Gate 2 판정**: 기준 1(부호 반전을 요구하는 엄격 해석) 미충족; 완화 해석에서도 E5−E1 macro-F1만 해당하고 이는 E1의 24일령 성능 하락에 기인. 기준 2(E7>E8 또는 E5>E4) 완전 미충족 → **FAIL**.
- 결론: 이 12영상·현 단서 세트에서는 "성장에 따라 예측에 유용한 단서 서열이 달라진다"는 가설이 지지되지 않는다. 시각 단서는 모든 일령에서 위치·기하보다 우수하고, 일령이 오를수록 전 단서 성능이 하락하며, 시간 순서·맥락 확장의 추가 이득은 관찰되지 않는다. 프로토콜 4.5에 따라 **RQ3(적응적 단서 선택) 진행 보류**.
- 후속 탐색(사전 등록 아님, Gate 2 재판정 없이는 RQ3 아님): 1초 창보다 긴 시간 창에서의 순서/움직임 이득, E5−E4 비교의 crop 크기·해상도 교란 분리, 일령별 class weight/샘플링 민감도, 프로브 용량(capacity) 변화.

---

## 7. 파일 지도

```
chickenAge/
├─ docs/
│  ├─ experiment_protocol_v2.md         # 현행 프로토콜 (이 문서)
│  └─ experiment_protocol_v1.md         # 폐기된 근접성 포함 초안 (이력)
├─ configs/
│  ├─ primary_subset.json               # 12개 stem·선별 기준 (v2)
│  ├─ video_disjoint_folds.json         # LOVO + cross-age fold
│  └─ rq2_config.json                   # RQ2 anchor/cue 설정
├─ scripts/
│  ├─ select_primary_subset.py          # manifest 검증, subset/folds
│  ├─ annotation_stats.py               # 기본 기술통계
│  ├─ gate1_phenomenon.py               # Gate 1 v2 현상 확인
│  └─ (RQ2 anchor/feature/eval 스크립트)
├─ rois/
│  └─ README.md                         # 폐기 안내
└─ analysis/
   ├─ gate1_report.md                   # Gate 1 판정 결과
   ├─ gate1_*.csv                       # Gate 1 표
   ├─ primary_*.csv                     # 주석 기술통계
   └─ (RQ2 산출물)
```

---

## 8. 참고 자료

- Big Broiler dataset GitHub: https://github.com/decide-ugent/big-broiler-dataset
- Big Broiler dataset page: https://decide.ugent.be/datasets/big-broiler/
- Cardoen et al., *Big Broiler: A Temporal Action Segmentation and Tracking Dataset*, CV4Animals @ CVPR 2025
- v1에서 참고한 비교 프로토콜: PanAf-FGBG (CVPR 2025), MooCap (CVPR 2026), Wang et al. (Animals 2026), Soster et al. (Poultry Science 2026)
