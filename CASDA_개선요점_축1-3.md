# CASDA 개선 요점 — 축 1·2·3

- **Repository**: https://github.com/hhjun321/CASDA (branch `approve`, 기준 commit `e7b52ad`)
- **작성일**: 2026-12-28
- **범위**: ① ROI 영역 검출(Stage A) · ② ControlNet 결함 생성(Stage B) · ③ clean 이미지 결함 합성(Stage C)
- **표기**: 경로는 저장소 루트 기준 `파일:라인`. "개선 방향"은 제안이며 미확정.

---

## 요약

| 축 | 핵심 문제 | 개선 방향 (제안) |
|---|---|---|
| ① ROI 검출 | ROI 256 고정 → 넓은 결함 잘림 / 최소 크기 필터 없음 / split 구분 없이 val·test 결함까지 추출 / 임계값 하드코딩 | train split 한정 추출, 적응형 ROI 크기, 최소 면적 필터, 원본 이진 마스크 별도 저장 |
| ② ControlNet 생성 | 3채널 힌트가 실제로는 grayscale / 라벨이 생성 결과가 아닌 힌트에서 유래 / 힌트–생성 정렬 검증 없음 / C2 10배 생성 | 진짜 3채널 힌트 + 재학습, 생성–마스크 정렬 IoU 필터, 클래스 배수 재조정 |
| ③ 합성 | 품질 점수 미산출(전부 0.5) → pruning 무효 / 호환성 매트릭스 키 불일치 / 배치 단조 / 밝기 보정 없음 | 품질 점수 연결·결함 영역 기준화, 매트릭스 키 수정, 배치 다양화, 픽셀 밝기 보정 |

---

## 축 1. ROI 영역 검출 (Stage A)

### 1.1 현재 동작

**ROI 크기·위치**
- 정사각, 한 변 = `min(max(base, defect + 2·64), h, w)` — `src/analysis/roi_suitability.py:195-211`
- `--roi_size` 기본 256 (`scripts/extract_rois.py:58`), 이미지 높이 256 → **사실상 항상 256×256**
- 결함 centroid 중심 배치 후 경계 clamp — `roi_suitability.py:214-231`
- 256보다 넓은 결함은 일부만 포함 — `roi_suitability.py:233-237`
- ±32px(step 8) 범위에서 continuity 최대 위치 탐색 — `roi_suitability.py:267-291`
- padding 64px fallback은 optimize가 None을 반환하지 않아 사실상 미사용 — `src/preprocessing/roi_extraction.py:222-236`

**결함 단위 분리**
- connectivity=2 connected component를 전부 ROI화, **최소 크기 필터 없음** — `src/analysis/defect_characterization.py:190-194`

**추출 소스**
- `train.csv`의 결함 이미지 **전체**에서 추출, split 필터 없음 — `roi_extraction.py:376`
- → 벤치마크 val/test 이미지의 결함이 ControlNet 학습 데이터와 합성 소스로 유입

**Suitability 점수**
- `0.5·matching + 0.3·continuity + 0.2·stability` — `roi_suitability.py:130-134`
- continuity = `0.6·uniformity + 0.4·avg_stability` — `src/analysis/background_characterization.py:325`
- 필터 `≥ min_suitability` (기본 0.5) — `roi_extraction.py:246`, `extract_rois.py:153-157`

### 1.2 하드코딩 임계값

| 위치 | 항목 | 값 |
|---|---|---|
| `defect_characterization.py:24-29` | high_linearity | 0.85 |
| | high_aspect / low_aspect | 5.0 / 2.0 |
| | high_solidity / low_solidity | 0.9 / 0.7 |
| | irregular_solidity | 0.75 |
| `background_characterization.py:33-36,39` | variance / weak_edge | 100 / 1.0 |
| | stripe_ratio / complex_freq | 1.5 / 0.3 |
| `roi_suitability.py:24-49` | defect–background matching 테이블 | — |
| `roi_suitability.py:137-142` | recommendation 경계 | 0.7 / 0.5 |
| `roi_extraction.py:219` | search_radius | 32 |

- 데이터 분석 권장값(high_linearity 0.70, aspect 8.2)과 실제 사용값(0.85, 5.0/2.0)이 다름

### 1.3 문제점

1. **넓은 결함 잘림** — 생성 학습과 라벨이 모두 부분 결함 기준
2. **미세 조각 ROI 혼입** — 노이즈성 ROI가 학습·합성 소스에 포함 가능
3. **split 누수** — val/test 결함이 합성 데이터로 학습셋에 재유입
4. **임계값 근거 부족** — 고정값이며 분석 권장값과 불일치

### 1.4 개선 방향 (제안)

- ROI 추출 소스를 **train split 결함 이미지로 한정**
- **적응형 ROI**: 결함 전체를 감싸는 크기로 crop → 512 resize (종횡비 큰 결함은 패딩 또는 타일 분할 검토)
- **최소 면적 필터** 추가 (값은 결함 면적 분포 기반 결정)
- **원본 이진 마스크를 ROI와 함께 저장** → 축 2·3의 라벨 GT로 사용
- 임계값을 데이터 분포(백분위·Otsu 등) 기반으로 재산정, 민감도 분석 대상화
- 중간 지표: ROI 크기·면적 분포, 잘림 비율, suitability 점수 분산

---

## 축 2. ControlNet 결함 생성 (Stage B)

### 2.1 현재 동작

**힌트 구성** (`src/preprocessing/hint_generator.py`)
- R (결함 형태): linearity>0.7 → skeleton=255 / solidity>0.8 → filled=200 / 그 외 내부 100·경계 255 — `:63-98`
- G (배경 구조): bg_type별 Sobel × (0.5 + 0.5·stability) — `:138-160`
- B (텍스처): 7×7 local variance, smooth 배경은 20 고정 — `:188-212`
- **최종 힌트 = `0.5R + 0.3G + 0.2B`를 3채널에 동일 복제한 grayscale** — `:252-258`

**프롬프트**
- 'detailed': `"{defect_desc} on {surface} with {texture} [(quality condition)], steel defect class {k}"` — `src/preprocessing/prompt_generator.py:164-176`
- negative prompt — `prompt_generator.py:283-290`

**학습**
- SD v1.5 + `sd-controlnet-canny`, 20 epoch, lr 1e-5
- 256 ROI → Resize(512) + CenterCrop(512) — `train_controlnet.py:121-122`
- 클래스별 샘플: cap 1200, rare(≤200) 전량 포함 — `controlnet_packager.py:358-385`

**생성**
- 512 고정 (`test_controlnet.py:687`), steps 30, CFG 7.5, conditioning scale 0.7 (`:664-667`)
- 입력 힌트 = 학습에 쓴 `train.jsonl` 힌트 그대로 — `test_controlnet.py:456-475`
- 클래스별 생성 배수 `{1:2, 2:10, 3:1, 4:2}` × compositions-per-roi(5~6)
- 합성 시 ROI 크기로 재축소 — `poisson_blender.py:152-157`, `compose_casda_images.py:829`

**검증**
- 원본 ROI 대비 SSIM·color·artifact·blur만 측정 — `run_validation_phases.py:101-106`
- **힌트–생성 결함 정렬 지표 없음**

### 2.2 문제점

1. **3채널 힌트가 실질적으로 1채널** — R/G/B 의미 분리가 모델에 전달되지 않음
2. **라벨 마스크 축소 가능성** (코드 기반 추론, 실측 필요)
   - 합성 단계가 grayscale 힌트를 "R 채널"로 간주해 127 threshold로 마스크 추출 — `poisson_blender.py:113-123`
   - 일반형 결함 내부값 ≈ 50 + 0.3G + 0.2B → 마스크에서 탈락, 경계·skeleton 위주로 bbox 축소·분할
3. **라벨이 생성 결과와 무관** — 마스크가 힌트에서 유래 (`compose_casda_images.py:816`, `poisson_blender.py:593`). 생성 결함이 힌트와 어긋나면 라벨 오류
4. **C2 10배 생성** — 라벨 오류가 소수 클래스에서 증폭 (7-seed 기준 C2 AP: Raw .417 → CASDA .366)
5. **반복 리샘플링** — 256 → 512 → ROI 크기, 미세 결함 디테일 손실 가능

### 2.3 개선 방향 (제안)

- 힌트를 **진짜 3채널**(R/G/B 분리)로 저장하고 ControlNet 재학습 (축 1의 train split 한정과 함께 재학습 1회로 통합)
- 라벨 GT = **축 1에서 저장한 원본 이진 마스크** (힌트 threshold 방식 폐기)
- **생성–마스크 정렬 지표** 도입: 생성 결함 영역 추정(원본 대비 차분/세그멘테이션) ↔ GT 마스크 IoU, 기준 미달 샘플 제외
- 클래스 배수 재조정: 정렬 필터 통과율 기준으로 C2 배수 결정
- conditioning scale(0.7) 등 생성 파라미터를 정렬 IoU 기준으로 재선정
- 중간 지표: 클래스별 정렬 IoU 분포, 필터 통과율, ROI-level FID

---

## 축 3. clean 이미지 결함 합성 (Stage C)

### 3.1 현재 동작

**배경 선택**
- clean 배경 = `train_images` 중 `train.csv`에 없는 이미지 — `scripts/compose_casda_images.py:144-153`, `:1075`
- 앞에서부터 최대 5,000장만 분석 — `compose_casda_images.py:432`
- 밝기: 생성 평균 ±30 → 후보<5면 ±60 → 해제, **배경 선택에만 사용** — `:597-625`
- 호환성 매트릭스 키 = `compact_blob` / `linear_scratch` / `scattered_defects` — `:90-103`
  - Stage A의 `irregular`, `general` 유형은 미매칭 → **무작위 배경** — `:629-639`

**배치**
- 원 roi_bbox 위치 기준, **x만 ±100px jitter, y 고정** — `:1241`
- scale U(0.875, 1.0) — `:1242`
- **회전 없음, 이미지당 결함 1개**, ROI당 5변형

**블렌딩**
- Poisson 기본 `NORMAL_CLONE` — `:1593`
- mask dilation 8px, Gaussian 21/7
- seamlessClone 실패 시 alpha 폴백 — `src/preprocessing/poisson_blender.py:378-384`
- **픽셀 단위 밝기·색 보정 없음**

**라벨**
- `PoissonBlender.generate_full_mask` → `compute_yolo_bboxes` (contour, 최소 면적 16)

**품질 점수 / Pruning**
- 공식 `0.4·color + 0.3·artifact + 0.3·blur` — `scripts/score_casda_quality.py:464-466`
- **결함 영역이 아닌 1600×256 전체 이미지 기준** — `score_casda_quality.py:274-285`
- 사용처: stratified top-k 정렬 — `src/training/dataset_yolo.py:503-514`, `dataset.py:354-364` / threshold 0.0 — `configs/benchmark_experiment.yaml:85`
- **실제로는 전부 0.5**
  - `test_controlnet.py:539-549`의 `generation_summary.json`에 `quality` 키 없음
  - Step 6 명령에 `--quality-json` 미지정 → `build_quality_map` 빈 dict (`compose_casda_images.py:300`) → `default_quality_score=0.5` (`:1206`, `:1612`)
  - `score_casda_quality.py`는 존재하나 파이프라인 미연결 (`configs/benchmark_experiment.yaml:42`에도 명시)

### 3.2 문제점

1. **Pruning 무효** — 점수가 모두 0.5라 top-k가 무작위 선택과 동일
2. **품질 점수 정의 부적합** — 전체 이미지 기준이라 결함 품질이 희석됨
3. **배경 매칭 버그** — `irregular`/`general` 유형이 무작위 배경으로 배치
4. **배치 다양성 낮음** — y 고정, 회전 없음, 1결함/이미지
5. **경계 이질감** — 픽셀 밝기 보정 없음, 8px dilation으로 주변 텍스처 번짐

### 3.3 개선 방향 (제안)

- **버그 즉시 수정**: 품질 점수 계산을 파이프라인에 연결, 호환성 매트릭스 키를 Stage A 유형 전체로 확장
- 품질 점수를 **결함 영역(마스크 주변 band) 기준**으로 재정의, 축 2 정렬 IoU와 결합해 pruning 기준화
- 배치 다양화: y 이동, 소각도 회전·flip, 이미지당 다중 결함 (실제 결함 위치·개수 분포 기반)
- 블렌딩: 결함 영역 픽셀 밝기·색 매칭, dilation 크기 축소 검토, `NORMAL_CLONE` vs `MIXED_CLONE` 비교
- 라벨: 축 1 원본 마스크를 배치 변환(이동·스케일·회전)에 동일 적용해 bbox 산출
- 중간 지표: BGD(경계 기울기 불연속), 결함 영역 품질 점수 분포, 라벨 정확도 표본 검사

---

## 축 간 의존 관계

```
축 1: train split 한정 + 적응형 ROI + 원본 마스크 저장
   │
   ├─▶ 축 2: 3채널 힌트 + ControlNet 재학습 + 정렬 IoU 필터 (GT = 축 1 마스크)
   │
   └─▶ 축 3: 품질 점수·매칭 버그 수정 + 배치/블렌딩 개선 (라벨 = 축 1 마스크 변환)
```

- 축 1 변경은 ControlNet 재학습을 요구하므로, 축 2의 힌트 변경과 **재학습 1회로 묶는 것**이 비용상 유리
- 축 3의 버그 수정(품질 점수 연결, 매트릭스 키)은 재학습과 무관하게 선행 가능

## 미확인 사항

- Drive 상 실제 metadata, 클래스별 ROI·생성·주입 수량, 품질 점수 분포
- grayscale 힌트 127 threshold로 인한 마스크 축소 정도 (실측 필요)
- `_quality_filter` / `_edge_filter` 세부 임계값
