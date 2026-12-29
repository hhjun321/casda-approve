# CASDA-002 plan — 1단계 구현 (결함 추출과 배경 사전 계산)

- 근거: `work/CASDA-002/spec.md`(승인 2026-12-29T15:17:54+0900), `CASDA_개선_SOP.md` 1단계
- 데이터 계약: `work/CASDA-002/contract.md`

## 1. 파일 구성

```
casda/
  __init__.py
  paths.py        # 환경변수 DATA, SPLIT, OUT → 경로
  rle.py          # Severstal RLE 디코드/인코드 (column-major, 1-based)
  defects.py      # 8-연결 연결성분, 크기 꼬리 표시, aspect·solidity
  steel_mask.py   # 검은 영역(강판 아님) mask
  cells.py        # 64px 셀 특징(AROMA 이식), 3분위 기준값, 셀 키
  empty_dist.py   # class별 실제/빈 경우 지표 분포
  groups.py       # bg 그룹 K 후보(8/10/12) KMeans + 샘플 그림
scripts/stage1_prepare.py   # 진입점. 단계별 산출물이 있으면 건너뜀
notebooks/01_stage1.ipynb   # Colab: Drive 마운트 → /content/tmp 복사 → 실행 → 출력 확인
tests/test_*.py              # pytest 단위 테스트 (합성 데이터)
requirements.txt
```

## 2. 모듈별 동작

### paths.py
- `DATA`: `train.csv`와 `train_images/`가 있는 폴더. `SPLIT`: split csv 경로(`#` 주석 줄 허용). `OUT`: 출력 루트. 출력 폴더는 `$OUT/stage1/`.
- 환경변수가 없으면 이름을 적은 오류로 멈춘다.

### rle.py
- `decode(rle, h=256, w=1600) -> uint8[h,w]`, `encode(mask) -> str`. column-major, 시작 위치 1-based. 빈 mask는 `""`.

### defects.py (SOP 1단계 1·2번)
- 입력: `train.csv` 중 split이 `train`인 행. val/test 이미지는 쓰지 않는다.
- class 행마다 RLE를 풀어 `cv2.connectedComponentsWithStats(connectivity=8)`로 나눈다. 성분 하나가 결함 하나다.
- 결함마다 bbox, 면적, 성분 RLE(이미지 전체 좌표), aspect(`axis_major_length / axis_minor_length`, skimage regionprops, 부축 0이면 major), solidity를 구한다.
- 크기 꼬리: class별 log10(면적)의 평균 μ, 표본 표준편차 σ(ddof=1). 면적 < 10^(μ−2.5σ) → `tail="low"`, 면적 > 10^(μ+2.5σ) → `tail="high"`, 나머지 `"none"`. 모두 저장하고, 하위 단계는 `low`를 뺀다.
- 기대값: `low` 제외 후 13,606개 (C1 2,071 / C2 218 / C3 9,993 / C4 1,324), 하한 C1 171.1 / C2 413.1 / C3 97.1 / C4 141.6px(±0.1). 약식 검증의 13,608은 하한을 정수로 반올림한 부산물이다(`corrections.md` C1).

### steel_mask.py (1단계 4번)
- `dark_mask(gray)`: 15×15 box blur 후 밝기 < `DARK_THR`(20) → 15×15 opening. True = 검은 영역.
- 대상: train 결함 이미지 + clean 이미지. 이미지마다 검은 영역 RLE와 비율을 저장한다.

### cells.py (1단계 5번)
- 셀: 64×64, 이미지당 4×25=100개, 행 우선(i*25+j).
- 특징: AROMA `scripts/distribution_profiling.py:213` `_extract_context_features`를 그대로 옮긴다(LBP P=8 R=1 uniform 10 bins, FFT 바깥 반경 > min(h,w)//4, 방향 18 bins).
- 셀마다 검은 비율(강판 mask 기준), 결함 겹침(어느 class든 결함 픽셀이 하나라도 있으면 True)을 함께 저장한다. AROMA처럼 결함 셀을 버리지 않고 표시만 한다.
- 3분위 기준값: clean 이미지 셀 중 검은 비율 < 0.5인 셀로 특징별 33.33·66.67 백분위.
- 셀 키: 특징별 `np.digitize(값, 기준값)` → 0..2, 키 = Σ d_f·3^(4−f) (0..242).
- 병렬: `multiprocessing.Pool(WORKERS)`, 이미지 단위.

### empty_dist.py (1단계 9번)
- class별로 `tail != low` 결함에서 최대 300개를 seed 42로 뽑는다.
- 실제: 결함 이미지에서 mask 안과 띠(17×17 dilation − mask)의 지표 4개.
- 빈 경우: 같은 mask를 같은 좌표에 두고 무작위 clean 이미지(seed 42)에서 같은 지표 4개.
- 지표: `mean`=|안 평균 − 띠 평균|/(띠 표준편차+1), `grad`=Sobel 크기에 같은 식, `lstd`=5×5 국소 표준편차에 같은 식, `ks`=32-bin 밝기 누적분포 최대 차.
- 결합 지표 기준값(p10)은 여기서 정하지 않는다(3단계·2단계 파라미터 비교).

### groups.py (bg 그룹 후보, SOP 1단계 6번의 앞부분)
- 이미지 표현: 셀 키 히스토그램(검은 비율 < 0.5이고 결함 겹침이 없는 셀만, 243칸, 합 1) → sqrt.
- 대상: train 결함 이미지 + clean 이미지 함께.
- K ∈ {8, 10, 12}: `KMeans(K, n_init=10, random_state=42)`.
- 저장: K별 라벨, 그룹별 이미지 수, 결함 이미지 비율, class별 이미지 수, 샘플 그림(그룹마다 clean 4장 + 결함 4장, 400×64로 줄여 한 줄).
- K 선택과 그룹 이름은 사람이 한다(CASDA-003).

### scripts/stage1_prepare.py
- 단계: `defects` → `steel` → `cells` → `empty` → `groups`. 산출물이 있으면 건너뛰고 `--force`로 다시 만든다.
- 옵션: `--limit N`(결함 이미지 N장 + clean N장만, smoke용), `--workers`, `--only <단계>`.
- 끝에 `$OUT/stage1/summary.json`(단계별 개수, 소요 시간, 기대값 대조)을 쓴다.

### notebooks/01_stage1.ipynb
- 셀 순서: Drive 마운트 → 환경변수 → 저장소 clone/pull → `pip install -r requirements.txt` → Drive에서 `/content/tmp`로 이미지 병렬 복사(같은 크기면 건너뜀) → `stage1_prepare.py` → 출력 확인 셀(파일 존재, `summary.json` 기대값 대조, 샘플 그림 표시).

## 3. 테스트
- pytest(합성 데이터):
  - RLE 왕복(무작위 mask, 빈 mask, 경계 픽셀).
  - 8-연결: 대각선으로만 닿은 두 덩어리는 한 성분, 떨어진 두 덩어리는 두 성분.
  - 꼬리: 로그 정규 표본에 극단값을 넣으면 `low`/`high`로 표시된다.
  - 검은 영역: 왼쪽 300px이 0인 이미지에서 검은 비율이 기대 범위.
  - 셀: 256×1600 입력 → (100, 5) 특징, 키 범위 0..242. AROMA 원본 함수와 같은 입력에 같은 값(AROMA 함수를 테스트 안에 그대로 복사해 대조).
- smoke: 로컬에서 `--limit 200`으로 전체 단계를 돌려 산출물 계약(contract.md)을 검사한다. 결과는 `evidence/<회차>/`.
- 전체 로컬 실행 1회: `defects` 기대값(13,606, 하한값) 대조. 나머지 단계는 Colab에서 돌린다.

## 4. 구현 순서와 의존
1. `rle`, `paths` → 2. `defects` → 3. `steel_mask` → 4. `cells` → 5. `empty_dist`, `groups`(병렬 가능) → 6. `stage1_prepare.py` → 7. 노트북.

## 5. 범위 밖
- bg 그룹 확정, subtype 판정, 계층 표, leaf 병합 (CASDA-003).
- Raw YOLO, 2·3단계.
- Drive 업로드 자동화(노트북에서 사용자가 실행).
