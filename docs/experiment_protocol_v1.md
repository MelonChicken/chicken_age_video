> **폐기 안내 (v2)**: 이 문서는 이력 보존용이다. 2026-12-28 프로토콜 v2에서 시설 ROI와 시설 근접성(RQ1) 축을 제거하고 RQ2 중심으로 재설계했다. 현행 기준은 `docs/experiment_protocol_v2.md`와 `analysis/gate1_report.md`를 따른다. 아래 ROI 주석·`NearFeeder/NearDrinker`·근접 베이스라인(B1) 내용은 더 이상 실행하지 않는다.

# Big Broiler 초기 실험 프로토콜 v1

**가제**: *Beyond Proximity: Investigating Growth-Dependent Visual Cue Reliance in Broiler Behavior Recognition*

- 작성일: 2026-12-28
- 상태: 데이터 다운로드 완료 전 사전 설계(pre-registration draft)
- 범위: **RQ1 현상 확인(근접성–행동 조건부 확률)** 과 **RQ2 베이스라인 평가 설계**까지. RQ3 모델 개발은 Gate 2 통과 후.
- 근거: Big Broiler v1 공개 저장소·DECIDE 페이지·원격 zip의 `dataset_manifest.csv`와 12개 주석 CSV를 직접 확인. 원격 zip에서 12개 주석만 스트리밍해 잠정 통계를 계산했다 (`analysis/README.md`).

---

## 0. 한 장 요약

| 항목 | 결정 |
|---|---|
| **1차 데이터** | Big Broiler v1, **Setup 1의 10·17·24일령 12개 영상** (일령별 4개, 모두 1920×1080·25fps) |
| **1차 분석 단위** | 개체-프레임(`(video, track, frame)`), 추론 불확실성은 **영상 cluster bootstrap**과 혼합효과모형으로 처리 |
| **1차 결과표** | 일령별 `P(Eat \| NearFeeder)`, `P(Drink \| NearDrinker)`, 보완확률(1−P), 평균 지속시간, 전환율, BBox 크기 |
| **1차 비교 기준** | B0 전체 유병률, B1 근접 규칙(Near→Eating/Drinking), B2 로지스틱(위치·크기·거리), B3 GBDT |
| **아직 하지 않는 것** | 새 모델 학습, 전체 102개 영상 사용, Setup 2/3 혼합, 26·29일령을 10·17·24와 직접 비교 |
| **가장 먼저 할 일** | 데이터 압축 해제 → `scripts/select_primary_subset.py` 검증 → **시설 ROI 12개 영상 수동 주석** → `scripts/annotation_stats.py` → RQ1 표 |
| **의사결정** | Gate 1(5.1) 통과 시 RQ2 진행; 실패 시 해당 가설 폐기 또는 재정의 |

핵심 원칙 하나: **Big Broiler에는 급이기·급수기 위치 주석이 없다.** 따라서 "근접" 변수는 영상 프레임에서 시설 polygon을 행동 라벨과 블라인드로 먼저 주석한 뒤 계산한다. 이 작업 없이 `NearFeeder`를 행동 라벨이나 개체 분포로 정의하면 순환 논리가 된다.

---

## 1. 실제 데이터에서 확인한 사실

### 1.1 Release 구조와 제약

- 원격 zip (`big-broiler_v1.zip`, 33.3GB) 구성: `annotations/` CSV 102개, `videos/` MP4 102개, `dataset_manifest.csv` 1개.
- **시설(급이기/급수기) ROI, 마스크, 환경 라벨 파일은 없다.** → 직접 주석 필요 (`rois/README.md`).
- 전체: 102개 영상, 3개 setup, 연령 10–40일, 25fps. manifest 합계 **3,659 tracks, 898,607 unique labelled frames, 6,670,416 bounding-box rows**.
- Setup별 연령 분포:

| Setup | 영상 수 | 연령(일) | 특징 |
|---|---:|---|---|
| Setup 1 | 49 | 10, 17, 24, 26, 29 | 중형 펜(9×4m). **10일령 데이터가 있는 유일한 setup** |
| Setup 2 | 47 | 14–40 | 소형 펜, 각도 카메라. 10일령 없음 |
| Setup 3 | 6 | 전부 32 | 천장 직하 카메라. 성장 비교 불가 |

- **Setup 1 안에서도 10·17·24일령은 1920×1080, 26·29일령은 2688×1520**이다. 따라서 10·17·24는 동일 해상도 3점 비교가 가능하지만, 26·29를 같은 성장 곡선에 붙이면 해상도·카메라 변화와 교란된다.
- 영상 길이: Setup 1의 12개 대상 영상은 manifest 기준 약 297–300초. 파일명의 `duration_min_bucket` 토큰(01/05)은 실제 길이(분)와 1:1이 아니므로 선택 기준은 `video_duration_sec`를 사용한다.
- 주석 CSV: `frame, track, x1, y1, x2, y2, actions_annotator_*, postures_annotator_*, actions_ground, postures_ground`. 좌표는 `[0,1]` 정규화. 한 행이 `(frame, track)`당 1개 bbox이며 `actions_ground`는 프레임당 단일 라벨(멀티라벨 아님).
- **대상 12개 영상의 `postures_ground`는 사실상 비어 있다**: 비공백 비율 최대 15%, 값은 `Locomotion` 하나뿐. → 자세(Standing/Sitting/Lying) 분석은 이 12개 영상에서 불가능. `actions_ground`만 사용한다.
- `actions_ground` 공백과 `Out_Of_Sight`, `Video_Problem`, `Other`가 존재한다. 특히 10일령은 공백이 많다(아래 표).
- 기본 split `TAS_{train,val,test}_track_ids_v1.json`은 **track ID 무작위 분할**(희소 행동 균형 greedy)이고 영상·일령 분리가 아니다. 같은 영상의 다른 개체가 train/test에 섞이므로 **성장 일반화 주장에는 사용 금지**. 우리는 영상 단위 분리를 새로 만든다 (`configs/video_disjoint_folds.json`).
- 영상 `092–101`은 주석자 3명이 동시 라벨링한 IAA holdout이다. 대상 12개 영상(028–039, 047)은 단일 주석자이다.

### 1.2 선별 가능한 성장 3점: Setup 1, 10·17·24일령 12개

| 일령 | 영상 수 | stems |
|---|---:|---|
| 10일 | 4 | `029_1_10_1920_299_0_01`, `031_1_10_1920_255_0_01`, `035_1_10_1920_203_0_01`, `037_1_10_1920_157_0_01` |
| 17일 | 4 | `028_1_17_1920_093_0_01`, `030_1_17_1920_195_0_01`, `039_1_17_1920_176_0_01`, `047_1_17_1920_128_0_01` |
| 24일 | 4 | `032_1_24_1920_162_0_05`, `033_1_24_1920_149_0_05`, `036_1_24_1920_209_0_05`, `038_1_24_1920_141_0_05` |

- 공통 조건: `setup_id=1`, `width=1920`, `way_of_tracking=0`, 25fps, 약 5분, holdout(092–101) 아님.
- `configs/primary_subset.json`에 기준·stem 목록·라벨/근접 정의가 고정되어 있다.
- 위 12개만으로 **일령별 4개 영상 cluster**가 확보된다. 개체 수(2,167 tracks)는 많지만, 독립적인 촬영 환경은 영상 4개뿐이라는 점을 모든 추론에 반영한다.

### 1.3 12개 주석 CSV만으로 계산한 잠정 통계 (ROI 항목 제외)

출처: 원격 zip에서 12개 CSV만 읽어 계산 (`analysis/primary_*.csv`). ROI가 필요한 급이기/급수기 조건부 비율은 아직 계산할 수 없다.

| 항목 | 10일령 | 17일령 | 24일령 |
|---|---:|---:|---:|
| 영상 수 | 4 | 4 | 4 |
| track 수 | 914 | 592 | 661 |
| annotation rows (frame×track) | 574,701 | 905,902 | 1,422,917 |
| unique frames (영상별 합) | 29,256 | 29,331 | 30,009 |
| **유효 관찰 비율** (공백·Out_Of_Sight·Video_Problem 제외) | 78.84% | 85.25% | 85.43% |
| `actions_ground` 공백 비율 | 17.92% | 6.46% | 6.09% |
| `Out_Of_Sight` 비율 | 3.05% | 8.00% | 7.87% |
| `Video_Problem` 비율 | 0.19% | 0.29% | 0.61% |
| 개체당 평균 관찰 시간 | **25.03 s** | **62.61 s** | **87.29 s** |
| BBox 평균 폭×높이 (프레임 가중, px) | 40.6×38.1 | 47.3×43.1 | 54.4×51.6 |
| Eat 비율 (유효 프레임 기준) | 16.72% | 9.32% | 6.80% |
| Drink 비율 (유효 프레임 기준) | 13.42% | 4.38% | 2.03% |
| Inactive 비율 (유효 프레임 기준) | 39.35% | 54.26% | 69.57% |
| 평균 행동 segment 지속시간 (유효·OOS/VP 제외) | 7.42 s | 18.12 s | 25.28 s |
| Eat segment 평균 지속시간 | 11.18 s | 26.90 s | 26.44 s |
| Drink segment 평균 지속시간 | 13.90 s | 16.71 s | 19.39 s |
| 행동 전환율 (유효 개체-분당) | 5.29 | 2.24 | 1.63 |
| 유효 관찰 bird-minutes 합계 | 302.05 | 514.85 | 810.38 |

영상별 변동도 크다: 공백 비율 **3.4–23.2%**, Out_Of_Sight **2.1–13.8%**. 10일령 공백이 특정 영상(23.2%, 21.8%)에 몰려 있어, 단순 풀링하면 영상 편향이 커진다.

**이 통계가 실험 설계를 바꾸는 지점**

1. **관찰 시간 교란**: 개체당 관찰 시간이 25s → 63s → 87s로 3.5배 증가한다. "행동 전환 횟수/지속시간"을 개체 단위로 단순 비교하면 24일령은 길게 관찰돼서 전환이 적게 보일 수 있다. → **고정 20초 관찰 창(first 20s)을 주 민감도 분석**으로 두고, 전환율은 **개체-분(minute) 당**으로 정규화한다.
2. **라벨 결측의 비무작위 가능성**: 10일령 공백 17.9%는 행동·위치와 무관하지 않을 수 있다. → ROI 지정 후 **시설 내부/외부, near/far별 공백률**을 비교하고, 차이가 크면 역확률 가중(IPW) 또는 경계분석(bounds)을 보고한다.
3. **자세 라벨 사용 불가**: `postures_ground`로 "서서 먹기/앉아서 먹기"를 분리하지 않는다.
4. **BBox 크기는 강한 성장 신호**(40→54px)이며, 근접 정의를 개체 크기로 정규화하지 않으면 24일령이 구조적으로 "멀다/가깝다"로 편향된다. → 아래 `d_rel = d / scale` 사용.
5. **영상 4개/일령**: track 2,167개를 독립 표본처럼 취급하면 CI가 과도하게 좁아진다. → 영상 cluster bootstrap + 영상 random effect; 영상별 추정치를 항상 같이 표시.

---

## 2. 데이터 선별 결론

### 2.1 역할 분담

| 데이터 | 역할 | 사용 여부 |
|---|---|---|
| **Big Broiler Setup 1, 10/17/24일령 12개** | RQ1·RQ2 1차 데이터 | **사용** |
| Big Broiler Setup 1, 26/29일령 | 동일 setup 후기 성장 외부 점검(선택) | 1차 비교에서 **제외** (2688 해상도 변화) |
| Big Broiler Setup 2 (14–40일) | 다른 펜·각도 카메라로의 외부 도메인 테스트 (추후) | 1차 제외, RQ3 이후 |
| Big Broiler Setup 3 (32일) | 성장 비교 불가 | 제외 |
| Big Broiler holdout 092–101 | 주석자 간 신뢰도(IAA)·최종 외부 평가 | RQ1/RQ2 학습·분석에서 제외, 동결 |
| Big Broiler unlabelled 223편 | 사전학습/반지도 추후 | 초기 제외 |
| PanAf-FGBG | 배경/카메라 분리 평가 프로토콜 참고 | 학습 데이터 아님 |
| MooCap | TAS 지표·벤치마크 설계 참고 | 학습 데이터 아님 |
| Cardoen (CV4Ag 2024 / Big Broiler 2025) | 탐지·분할 기준선, split 주의점 | 참고 |
| Wang et al. (Animals 2026) | Cross-age matrix 비교 프로토콜 | 참고 (수치 직접 비교 불가) |
| Soster et al. (Poultry Science 2026) | 시설 zone = 시설 반지름 + 개체 크기 버퍼 | 근접 정의 근거 |

### 2.2 선별 규칙 (스크립트로 검증)

```bash
# 압축 해제 후 (예: ../big-broiler)
python scripts/select_primary_subset.py --data-root ../big-broiler
```

- `setup_id==1`, `age in {10,17,24}`, `width==1920`, `way_of_tracking==0`, `video_id not in [92,101]`.
- 결과: 12개 영상, 일령별 4개; `analysis/primary_subset_manifest.csv`와 `configs/video_disjoint_folds.json` 생성.
- 데이터가 아직 없어도 `--manifest dataset_manifest.csv --skip-file-check`로 선별표를 미리 검증할 수 있다(이미 검증 완료).

### 2.3 표본 크기와 일반화 범위

- 영상 cluster: 12개 (일령별 4). track: 2,167개. 유효 개체-분: 1,627분.
- 따라서 주장 범위는 **"이 펜(Setup 1), 이 촬영 조건, 이 12개 영상"**으로 제한한다. 다른 펜/품종/조명으로의 일반화는 별도 검증(Setup 2, 추후) 없이는 주장하지 않는다.
- 4개 영상/일령으로 검출 가능한 효과는 큼(예: 조건부 확률 10%p 이상 차이). 작은 차이는 검출력이 낮음을 명시한다.

---

## 3. 조작적 정의 (Operational definitions)

### 3.1 라벨과 유효 프레임

- `actions_ground`가 공백이거나 `Out_Of_Sight`, `Video_Problem`이면 **유효하지 않은 프레임**으로 제외.
- RQ1 이진 결과:
  - `y_eat = 1` if `actions_ground == "Eat"`, else `0` (유효 프레임 중).
  - `y_drink = 1` if `actions_ground == "Drink"`, else `0`.
- RQ2 6-class 핵심 라벨: `Eat, Drink, Inactive, Locomotion, Explor_Forag, Preening`; 나머지 유효 행동은 `Other`로 묶음. 세그먼트 지표에서는 `Other`를 background로 제외(저장소 `iaa/metrics.py` 관례와 동일). 프레임 지표는 `Other` 포함 7-class 정확도와 6-class macro-F1을 함께 보고.
- `Drink`는 실제 물 섭취량이 아니라 주석 정의상 "음수기 쪽으로 머리를 들고 접촉 시도/접촉" 행동이다. 물 섭취량으로 해석하지 않는다.
- 자세(`postures_ground`)는 사용하지 않는다.

### 3.2 시설 ROI (신규 주석)

- 대상 12개 영상 각각에 급이기·급수기 polygon을 원본 픽셀 좌표로 주석 (`rois/{stem}.json`, 스키마는 `rois/README.md`).
- **블라인드**: 주석자는 행동 라벨/오버레이를 보지 않고 시설 외곽만 그린다. 개체가 모인 영역이 아니라 시설 물리적 경계를 따른다.
- 정적 카메라 확인: 시작·중간·끝 프레임에서 ROI 정합 확인. 움직이면 `camera_static=false`로 표시하고 우선 제외.
- 신뢰도: 최소 3개 영상(일령별 1개 이상), 가능하면 12개 모두 2명 독립 주석 → polygon IoU ≥ 0.80 채택; 미달 시 합의. 불일치가 큰 시설은 민감도 분석(주석자 B ROI로 재계산).
- 시설이 화면에 없거나 완전히 가려 판별 불가면 `visible=false`; 해당 시설 결과에서 그 영상을 제외하고 결측 수를 표에 명시.
- 여러 급이기/급수기가 있으면 같은 종류 중 **가장 가까운 polygon까지의 거리**를 사용하고, 영상별 시설 수를 기록.

### 3.3 근접도 정의

프레임 t, 개체 i에 대해:

- bbox 픽셀 좌표: `(x1*W, y1*H, x2*W, y2*H)`, 폭 `w`, 높이 `h`.
- 개체 기준점(주): bbox **하단 중앙** `p = ((x1+x2)/2, y2)` (바닥 접촉점 근사).
- 개체 크기 척도(주): `s = sqrt(w * h)` (px).
- 시설 polygon까지 거리 `d` = `p`에서 가장 가까운 시설 경계까지의 유클리드 거리 (polygon 내부면 0).
- **정규화 거리**: `d_rel = d / s`.
- **Near 정의(주)**: `NearFeeder = (d_feeder_rel ≤ 1.0)`, `NearDrinker = (d_drinker_rel ≤ 1.0)`.
  - τ=1.0은 Soster et al.의 "급수기: 개체 직경 버퍼, 급이기: 급이기 반지름 + 개체 직경"과 같은 스케일의 정의다. 단, Soster의 일령별 공식이 아니라 **그 프레임에서 관측된 bbox 크기**를 사용해 일령 정보 누출과 외형 추정 오차를 피한다.
- 민감도 분석:
  - τ ∈ {0.25, 0.5, 0.75, 1.0, 1.5}
  - 기준점: bbox 중심, 하단 중앙
  - 척도: `sqrt(w*h)`, `h`, `max(w,h)`
  - 대안 정의: bbox가 ROI와 겹치거나 `d ≤ 0.5*s` ("footprint overlap")
  - 고정 픽셀 임계(예: 30px)는 교란 확인용으로만 보고(주 정의 아님)
- 급이기·급수기 모두에 near인 프레임은 별도로 개수·비율을 보고, 주 분석은 각 시설 조건부로 따로 계산하며, 민감도로 both-near 제외를 보고한다.

### 3.4 구간(segment)과 이벤트

- 개체 track을 `frame` 오름차순으로 정렬; `frame` 간격이 1이 아니거나 `actions_ground`가 바뀌면 새 segment.
- 유효하지 않은 프레임(공백/OOS/VP)은 구간을 끊는다.
- 평균 행동 지속시간 = segment 길이(초)의 평균(주: 유효 core 행동, OOS/VP 제외; `Other`는 별도 보고).
- **전환율** = (연속된 두 유효 프레임의 행동이 다르고 frame 간격이 1인 경우의 수) / 유효 관찰 개체-분. 개체별 관찰 시간 차이를 제거하기 위해 개체-분당으로 계산.
- 평균 BBox 크기: 프레임 가중 평균 폭/높이(px)와 영상별 평균의 평균±SD를 함께 보고.

---

## 4. 입력과 출력 (Inputs / Outputs)

### 4.1 Phase 1 — RQ1 현상 확인 (모델 학습 없음)

**입력**

| 입력 | 형식 | 설명 |
|---|---|---|
| 주석 CSV 12개 | `annotations/{stem}.csv` | frame, track, bbox(정규화), actions_ground |
| 시설 ROI 12개 | `rois/{stem}.json` | 급이기·급수기 polygon(px), `camera_static`, `visible` |
| 영상 메타 | `dataset_manifest.csv` | 해상도, fps, 길이, track 수 |
| ROI 주석자 파일(선택) | `rois/{stem}__annotator*.json` | IoU 신뢰도 계산용 |

**출력 산출물**

| 파일 | 단위/컬럼 |
|---|---|
| `analysis/proximity_events.parquet` | 1행 = 유효 `(stem, track, frame)`: `age, frame, track, x1_px..y2_px, w_px, h_px, scale_px, point_x, point_y, d_feeder_px, d_feeder_rel, near_feeder, d_drinker_px, d_drinker_rel, near_drinker, action, is_eat, is_drink` |
| `analysis/rq1_summary_by_age.csv` | 1행 = 일령(필요 시 영상): 표본 수, `P(Eat|NearFeeder)`, `P(Eat|FarFeeder)`, `P(Drink|NearDrinker)`, `P(Drink|FarDrinker)`, 보완확률, CI, 지속시간, 전환율, BBox |
| `analysis/rq1_by_video.csv` | 영상별 동일 지표 + blank/Near 비율 |
| `analysis/rq1_models.json` | 혼합효과 로지스틱 계수/OR/CI, 연령×근접 상호작용, 민감도 결과 |
| `analysis/rq1_baselines.csv` | B0/B1/B2/B3의 AUROC, AUPRC, balanced accuracy, Brier, log-loss, Precision/Recall/F1 |

### 4.2 Phase 2 — RQ2 시각적 단서별 베이스라인

**샘플 정의**: anchor frame을 5프레임 간격(5fps)으로 샘플링, 각 anchor 중심으로 25프레임(1초, 25fps) 창을 사용. 라벨은 anchor 프레임의 6-class(+Other) 행동. 전체 25fps 평가는 temporal 모델에서 추가.

| ID | 입력 (cue) | 구체적 정의 | 베이스라인 모델 | 측정 목적 |
|---|---|---|---|---|
| E1 | Position-only | 25프레임의 `(cx/W, cy/H)` 시퀀스 + 프레임 내 이동량. bbox 크기·외형 없음 | MLP / 1D-CNN | 절대 위치 정보의 유용성 |
| E2 | Geometry-only | 25프레임의 `(w/W, h/H, w/h, area/(W·H))`. 절대 좌표·외형 없음 | MLP | 신체 크기·형태 정보 |
| E3 | Context-only | focal bbox를 3× 확장한 crop에서 **focal bbox 영역을 주변 배경으로 마스킹**한 RGB 25프레임. 다른 개체는 남을 수 있음 | 2D CNN + temporal pool | 시설·환경 맥락 (엄밀한 배경-only는 전체 개체 detector 마스킹이 필요; 현 단계는 focal-masked context로 명명) |
| E4 | Tight crop | focal bbox 1.2× crop, 224×224 RGB, 25프레임 | 2D CNN(ResNet-18) + temporal pool | 외형 중심 정보 |
| E5 | Expanded crop | focal bbox 3× crop, 224×224 RGB, 25프레임 | 2D CNN(ResNet-18) + temporal pool | 외형 + 주변 시설 맥락 |
| E6 | Optical flow | E5 crop의 25프레임 optical flow (Farneback 또는 RAFT; magnitude 1ch + direction 2ch) | 3D CNN / temporal pool | 움직임 정보 |
| E7 | RGB video | E5 crop의 RGB 25프레임 시퀀스 | 3D CNN(R(2+1)D-18) 또는 video transformer | 전체 정보 |
| E8 | Shuffled video | E7과 동일 입력·모델에서 25프레임 순서를 창마다 무작위로 섞음 | E7과 동일 | 시간 순서 정보의 가치 |

- E1/E2/E3/E4/E5/E6/E7/E8은 "해당 단서만으로 행동을 얼마나 맞히는가(단서 충분성)"을 측정한다. 실제 RGB 모델이 그 단서에 의존하는지는 후속 마스킹·교란(counterfactual occlusion) 실험으로 분리한다(RQ2 후반).
- E4/E5는 focal crop이므로 카메라 절대 위치가 제거되지만, crop 내 시설 외형으로 위치 단서가 일부 남을 수 있다. E1(절대 위치)과 E5(확장 맥락)를 함께 비교해 분리한다.
- 딥 모델은 **ImageNet 사전학습 backbone 동결 + linear probe**를 주 베이스라인으로 하고, fine-tuning은 보조로 보고한다(일령별 학습 영상 3개로 from-scratch 학습은 불안정).

**출력**

| 파일 | 내용 |
|---|---|
| `analysis/rq2_samples.csv` | anchor별 `stem, age, track, frame, label6/Other, valid` |
| `analysis/rq2_predictions_{cue}.parquet` | anchor별 예측 확률/클래스 (fold별) |
| `analysis/rq2_metrics_by_age_cue.csv` | age × cue × fold별 frame/segment 지표 |
| `analysis/rq2_summary.csv` | age × cue 평균±SD, cue 이득(`E7 − E1/E2/E4` 등) |

---

## 5. 베이스라인과 평가 방식

### 5.1 RQ1: 조건부 확률 표와 통계 검정

**주 표(일령별)**

| 지표 | 정의 |
|---|---|
| `P(Eat \| NearFeeder, a)` | 유효한 NearFeeder 개체-프레임 중 `actions_ground == Eat` 비율 |
| `P(Drink \| NearDrinker, a)` | 유효한 NearDrinker 개체-프레임 중 `Drink` 비율 |
| Non-Eating / Non-Drinking | `1 − P(...)` |
| Far 비교 | `P(Eat \| FarFeeder, a)`, `P(Drink \| FarDrinker, a)` 및 risk difference, odds ratio |
| 평균 행동 지속시간 | core 행동 segment 평균(초), Eat/Drink 별도, median·p90 |
| 행동 전환율 | 유효 개체-분당 전환 수 (고정 20s 창 민감도 포함) |
| 평균 BBox | 폭·높이 px, 프레임 가중 및 영상별 평균±SD |

**추정 원칙**

- 주 수치 = bird-frame 가중(시간 비중) 조건부 확률. 보조 = track별 비율의 평균(track 가중) — 개체 수가 다른 영상 영향 확인.
- 95% CI: **2단계 cluster bootstrap** — 일령 내에서 영상 4개를 복원추출, 각 영상 내에서 track을 복원추출, track 내 프레임 샘플링(또는 cluster bootstrap 1,000회). 영상 4개라는 한계 때문에 CI가 넓게 나오는 것이 정상이며, 영상별 점을 함께 표시한다.
- 영상·track 내 시간적 자기상관: 추론은 프레임 독립을 가정하지 않는다. 혼합효과모형에는 `(1|video)` + `(1|track)` random intercept, 고정효과에는 연령, `log(bbox_area)`, `d_rel`, 관찰 시간 등을 포함. 민감도로 25프레임(1fps) 다운샘플링, 20초 고정 창, 연령별 영상 leave-one-out.
- 모형(순차 투입으로 교란 감소 확인):
  1. `Eat ~ Age` (NearFeeder 프레임만)
  2. `+ log(bbox_area)`
  3. `+ d_feeder_rel + observed_time`
  4. 전체 유효 프레임: `Eat ~ Age * NearFeeder + log(bbox_area) + d_feeder_rel + observed_time + (1|video) + (1|track)`
  - Drinking도 동일하게 반복. 계수는 OR(95% CI)로 보고. `Age × NearFeeder`가 유의하고 Near 내 연령 효과가 남으면 "근접성의 행동 예측력이 성장에 따라 변한다"는 근거.
- 결측·선택 점검: ROI 내부/외부, near/far별 공백률과 OOS 비율 비교. 차이가 크면 ① 공백을 Eat=0/Eat=1 극단으로 두는 bounds, ② IPW(공백 확률 모델) 결과를 함께 보고.

**베이스라인 사다리**

| ID | 모델 | 입력 | 목적 |
|---|---|---|---|
| B0 | 전체 유병률(최빈 클래스) | 없음 | 하한 기준 |
| B1 | 근접 규칙: NearFeeder→Eating, NearDrinker→Drinking | `near_feeder`, `near_drinker` | 기존 스마트팜식 근접 추정의 신뢰도(P, Recall, F1, PPV) |
| B2 | 로지스틱 회귀 | `near_feeder`, `near_drinker`, `d_rel`, `bbox` 크기, `cx,cy`, `age`(+상호작용) | 근접+위치+크기 설명력, 보정(calibration) |
| B3 | HistGradientBoosting | B2 + 이동 속도, 시간, track 통계 | 비선형 기준선 |
| B4(추후) | 2D CNN(외형/맥락) | E3/E4/E5 | RQ2 연결 |

- B1/B2는 **동일 영상 내 평가(train/test 분리 없음)**가 아니라 leave-one-video-out(4 fold/일령)로도 평가한다. B1은 파라미터가 없으므로 전체 기술통계와 fold 일관성만 본다.
- B2/B3 지표: AUROC, AUPRC(Eat/Drink), balanced accuracy, F1, Brier, log-loss, 일령별 calibration(예측확률-관측확률 구간별).

**Gate 1 (사전 등록 기준 제안)**

다음 **모두** 충족하면 RQ2 진행:
1. Eat 또는 Drink 중 하나 이상에서 10일 vs 24일 `|ΔP(target|Near)| ≥ 10%p` (또는 OR ≥ 1.5 / ≤ 0.67)이고 95% cluster bootstrap CI가 0을 포함하지 않음.
2. 고정 20초 관찰 창, `log(bbox_area)` 보정, τ 민감도(0.5–1.5)에서도 같은 방향; 효과 크기가 5%p 이상 유지되고 CI가 null을 제외.
3. 영상 수준 일관성: 10일 영상 4개 × 24일 영상 4개의 16쌍 중 ≥12쌍(75%)에서 같은 방향. leave-one-video-out에서도 방향 유지.
4. 결측률 차이(10일 공백 17.9%)만으로 설명되지 않음: 시설 내·외/근·원 공백률 보정 또는 bounds 분석 후에도 결론 유지.

하나라도 실패하면 "성장에 따른 근접-행동 조건부 확률 변화"는 이 데이터에서 **폐기 또는 보류**하고, 다음 단계(RQ2)로 넘어가지 않는다. 표본이 작아 CI가 넓다면 "차이 없음"이 아니라 "검출력 부족"으로 구분해 보고한다.

### 5.2 RQ2: 단서별 분류 성능과 시간적 분할 성능

**분할**

- `configs/video_disjoint_folds.json`:
  - `within_age_lovo`: 일령별 4-fold leave-one-video-out (train 3 영상 / test 1 영상).
  - `cross_age`: 6개 방향(10→17, 17→10, 10→24, 24→10, 17→24, 24→17): train = 출발 일령 4개, test = 도착 일령 4개.
- **금지**: 같은 영상의 다른 track을 train/test에 나누는 split, canonical track-ID split.

**프레임 지표 (anchor 단위)**

- 6-class macro-F1 (Eat, Drink, Inactive, Locomotion, Explor_Forag, Preening; `Other` 제외), balanced accuracy, per-class F1/AP, `Eat`/`Drink` AUPRC.
- 7-class accuracy(Other 포함) 보조.
- 일령별·단서별 평균±SD(4 fold). 단서 효과 크기 = paired fold 차이, 영상 cluster bootstrap CI.

**시간/이벤트 지표 (track 단위; 25fps 또는 예측 재구성)**

| 지표 | 정의 |
|---|---|
| Frame accuracy / F1 | 유효 프레임 기준 정확도 및 6-class macro-F1 |
| Segmental F1@{0.10, 0.25, 0.50} | 같은 클래스 segment를 temporal IoU ≥ 임계값으로 greedy matching, precision/recall의 F1 (macro: 6 core classes; micro 별도). 저장소 `iaa/metrics.py`의 `segmental_f1`와 동일한 IoU 정의 |
| Edit score | background/Other 제거한 예측·정답 행동 순서의 정규화 Levenshtein 유사도 = `1 − edit/max(len)` |
| Boundary MAE | 매칭된 segment의 시작·종료 프레임 절대오차 평균 (초 = 프레임/25) |
| Duration Error | 클래스별 `\|Σpred 지속시간 − Σgt 지속시간\| / Σgt 지속시간` (부호 있는 over/under도 보고) |
| Event Count Error | 클래스별 `(N_pred − N_gt)/N_gt`; 과분할(+)·과소분할(−) 방향 |
| 과분할률 | GT segment 1개가 예측에서 ≥2개로 분리된 비율 |

- 경계 정의: 라벨이 바뀌는 첫 프레임을 시작, 마지막 프레임+1을 끝으로 한다.
- RQ2 Gate 2 제안: ① 연령에 따라 단서 순위/이득이 유의하게 변한다(예: E4-E7 격차가 10→24에서 커지고, E1/E2 또는 E5는 상대적으로 안정; 영상 bootstrap CI가 겹치지 않음, 효과 ≥5%p, fold ≥3/4 일관) **그리고** ② E7 > E8 (시간 순서 이득) 또는 E5 > E4 (맥락 이득)가 일령에 따라 달라짐. 모든 단서가 일령별로 동일하면 RQ2 가설 폐기.

### 5.3 RQ3 연결(참고, 지금 실행하지 않음)

- Gate 2 통과 후에만 적응적 단서 선택/게이팅 모델을 제안한다.
- 평가는 **leave-one-age-out**(예: 10+17 학습→24 평가 등 3방향) + **Setup 2 외부 도메인**(다른 펜·각도, 14–40일)에서 사전 정의된 최강 고정 베이스라인(E7 또는 E5) 대비 이득으로 제한한다.
- 테스트 시점에 일령을 모르는 조건과 아는 조건을 분리해 보고한다(일령 라벨 누출 방지).

---

## 6. 실행 순서 체크리스트

### Phase 0 — 데이터 도착 직후 (0.5–1일)
- [ ] 압축 해제; `dataset_manifest.csv` 경로 확인 (`BIG_BROILER_DATA` 또는 `--data-root`)
- [ ] `python scripts/select_primary_subset.py --data-root <path>` → 12개 stem·folds 검증
- [ ] `python scripts/annotation_stats.py --data-root <path>` → `analysis/primary_*.csv` 재생성 및 1.3 표와 일치 확인
- [ ] 대상 12개 영상에서 시설 가시성·카메라 고정성 확인(ROI 주석 전 사전 점검)
- [ ] `rois/README.md` 절차로 시설 ROI 주석(최소 3개 2인 독립, 가능하면 12개 전부)

### Phase 1 — RQ1 현상 확인 (1–2일)
- [ ] `analysis/proximity_events.parquet` 생성 (bbox→픽셀 변환, `d_rel`, `near_*`)
- [ ] ROI 신뢰도(IoU) 및 near/far별 공백률 표
- [ ] `rq1_summary_by_age.csv`, `rq1_by_video.csv` (cluster bootstrap CI 포함)
- [ ] B0/B1/B2/B3 베이스라인 평가
- [ ] 혼합효과모형 + 민감도(τ, 기준점/척도, 20s 창, bbox 보정, 결측 bounds)
- [ ] **Gate 1 판정 회의록 작성** → 통과/폐기 결정

### Phase 2 — RQ2 (Gate 1 통과 시, 1–2주)
- [ ] anchor 샘플·E1–E8 입력 생성 스크립트, fold 고정
- [ ] B0–B5(또는 linear probe) 학습·평가; 영상별 예측 저장
- [ ] frame/segment 지표 표 및 age×cue 상호작용 분석
- [ ] **Gate 2 판정** → RQ3 설계 여부 결정

---

## 7. 교란·한계 등록부 (반드시 결과표에 병기)

| # | 교란/한계 | 실제 근거 | 대응 |
|---|---|---|---|
| 1 | 영상 cluster가 일령별 4개뿐 | manifest | 영상 cluster bootstrap, 혼합효과모형, 영상별 점 표시, 일반화 범위 축소 |
| 2 | 개체 관찰 시간 차이 | 25.0 / 62.6 / 87.3 s | 20초 고정 창, 개체-분당 전환율, 관찰시간 보정 |
| 3 | 라벨 공백 비율 차이 | 17.9 / 6.5 / 6.1%; 영상별 3.4–23.2% | 유효 프레임만 사용, near/far·ROI 내외 공백률 점검, IPW/bounds |
| 4 | Out_Of_Sight 비율 차이 | 3.1 / 8.0 / 7.9% | 분모에서 제외, 영상별 가시성 점검, 민감도 |
| 5 | 자세 라벨 결측 | 12개 영상 postures_ground 최대 15% nonempty, 값은 Locomotion뿐 | 자세 분석 제외, actions_ground만 사용 |
| 6 | 일령과 BBox 크기(r=강한 상관) | BBox 폭 40.6→47.3→54.4px | `d_rel=d/s` 정규화, `log(bbox_area)` 보정, bbox 공통지지/층화 민감도; 연령 효과와 크기 효과의 완전 분리는 불가함을 명시 |
| 7 | 해상도·setup 변화 | 26/29일령 2688×1520; Setup2 다른 펜 | 1차는 10/17/24·Setup1만; 26/29·Setup2는 외부 테스트로 분리 |
| 8 | 시설 ROI 미제공 | zip에 ROI 없음 | 신규 주석, 블라인드, 2인 IoU, 채택/민감도 |
| 9 | 주석자 1명 | 12개 영상 비-holdout | holdout 092–101 IAA로 일반 라벨 신뢰도 보고, 12개 영상 자체 IAA는 없음 |
| 10 | 단일 라벨·행동 중복 불가 | CSV 1프레임 1라벨 | "서서 먹기" 등 자세×행동 조합 분석 안 함 |
| 11 | 세그먼트 정의 민감도 | gap/공백 처리 | gap/action change 규칙 고정, 최소 길이(예: 5프레임) 민감도 |
| 12 | 근접 정의 민감도 | τ, 기준점, 척도 | τ grid, point/scale 대안, footprint overlap, 고정 px 비교 |
| 13 | `Drink`는 섭취량 아님 | ethogram: 접촉 시도 포함 | "Drinking behavior"로만 해석, 물 섭취량 주장 금지 |
| 14 | 일령별 동시 주석 개체 수 차이 | tracks/frame 19.7 / 30.8 / 47.4 | 비율 지표 중심, 영상별 동일 가중 보조, track cluster |

---

## 8. 참고 자료

- Big Broiler dataset GitHub: https://github.com/decide-ugent/big-broiler-dataset (README, `config.py`, `filename_utils.py`, preprocessing steps, `iaa/metrics.py`, `preprocessing/TAS_*_v1.json`)
- Big Broiler dataset page (DECIDE): https://decide.ugent.be/datasets/big-broiler/
- Big Broiler release: https://datasets.ilabt.imec.be/broilertracking/big-broiler_v1.zip (`dataset_manifest.csv` 및 12개 주석 CSV 직접 확인)
- Cardoen et al., *Big Broiler: A Temporal Action Segmentation and Tracking Dataset*, CV4Animals @ CVPR 2025
- Soster et al., *Behavioral patterns in broiler chickens monitored with a multi-view tracking system*, Poultry Science 2026 (시설 zone을 시설 반지름 + 일령별 개체 직경으로 정의)
- PanAf-FGBG (CVPR 2025), MooCap (CVPR 2026), Wang et al. (Animals 2026), Cardoen et al. (CV4Ag 2024): 선행 검토에서 정리한 프로토콜·비교 기준. 본 문서의 1차 데이터 분석에는 사용하지 않음.

---

## 부록 A. 파일 지도

```
chickenAge/
├─ docs/experiment_protocol_v1.md      # 이 문서
├─ configs/
│  ├─ primary_subset.json              # P12 선별 기준·stem·라벨/근접 정의
│  └─ video_disjoint_folds.json        # LOVO + cross-age fold 정의 (스크립트 생성)
├─ scripts/
│  ├─ select_primary_subset.py         # manifest 검증, subset/folds 생성
│  └─ annotation_stats.py              # 로컬 주석 CSV로 1.3 통계 재생성
├─ rois/
│  └─ README.md                        # ROI 주석 절차·JSON 스키마
└─ analysis/
   ├─ README.md
   ├─ primary_subset_manifest.csv
   ├─ primary_video_summary.csv
   ├─ primary_class_frames.csv
   ├─ primary_class_segments.csv
   ├─ primary_transitions.csv
   └─ primary_descriptive_by_age.csv
```
