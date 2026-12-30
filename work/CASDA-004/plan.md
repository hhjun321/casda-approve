# CASDA-004 plan — 2단계 학습 데이터 (줌 crop 메타데이터, 검증 분리, 샘플링)

- 근거: `work/CASDA-004/spec.md`(승인 2026-12-30T09:40:30+0900), `CASDA_개선_SOP.md` 2단계 2·4·5·7·8번
- 데이터 계약: `work/CASDA-004/contract.md`
- 입력: `$OUT/stage1/` (`defects.csv`, `steel_mask.csv`, `bg_groups.npz`, `defect_leaf.npz`, `hierarchy.csv`)
- 출력: `$OUT/stage2/`. 이미지 파일은 만들지 않는다(S2).

## 1. 파일 구성

```
casda/crops.py              # crop 기하(배율, bucket, 창 범위), 넓은 결함 창 후보, 겹침 무리
casda/holdout.py            # class별 이미지 단위 검증 분리
casda/sampling.py           # 샘플링 가중치
casda/crop_loader.py        # 학습 때 쓰는 crop 잘라내기(원본 → bucket 크기 이미지·mask·loss 가중치 영역). CASDA-005가 import
scripts/stage2_prepare.py   # 진입점: holdout → crops(cap 3·4·6) → wide → weights. 산출물 있으면 건너뜀, --force/--limit/--only
notebooks/02_stage2.ipynb   # Colab: Drive 마운트 → stage1 산출물 확인 → stage2_prepare.py → 출력 확인
tests/test_crops.py, tests/test_holdout.py, tests/test_sampling.py, tests/test_crop_loader.py
tests/test_contract.py      # stage2 산출물 계약 검사 추가
```

새 의존성 없음.

## 2. 동작

### 공통
- 중심 결함: `defects.csv`의 `tail != "low"` (S5). 결함마다 crop 하나.
- 좌표: 원본 px(이미지 256×1600). bucket은 (가로, 세로) 캔버스 px: 0 (512,512), 1 (128,512), 2 (256,512), 3 (384,512), 4 (512,128), 5 (512,256), 6 (512,384). 1~3은 세로가 긴 창, 4~6은 가로가 긴 창.
- 띠: mask 바깥 8px(원본 px), SOP 용어집과 같다.

### crops.py — 일반 결함 (SOP 2단계 4번)
- 상자: bbox에 여백 16px씩(합 32px) → `w0 = w+32`, `h0 = min(h+32, 256)`(이미지 높이를 넘지 않게 자름, `corrections.md` C1), 긴 변 `L = max(w0, h0)`. 세로가 긴 결함은 L = 256 → z = 2 세로 bucket 일반 crop.
- `L > 256`이면 넓은 결함(아래). 아니면:
  - 배율 `z = min(cap_c, 512 / L)`. `L ≤ 256`이므로 z ≥ 2.
  - bucket: 상자 방향(가로가 길면 4~6, 세로가 길면 1~3, 같으면 0)에서 짧은 변이 `상자 짧은 변 × z` 이상인 것 중 가장 작은 것. 없으면 0(512×512). 이렇게 하면 창이 상자를 항상 덮는다(가까운 비율만 보면 짧은 변이 상자보다 짧아질 수 있음).
  - 원본 창 크기: `win_w = round(bucket_w / z)`, `win_h = round(bucket_h / z)`. 상자보다 남는 부분이 원본 배경을 넓힌 부분이다.
  - 창 왼쪽 위 허용 범위: 상자를 덮는 위치 `[box_x1 − win_w, box_x0]` ∩ 이미지 안 `[0, 1600 − win_w]`(y도 같은 식, 이미지 높이 256). 학습 때 이 범위에서 균등하게 뽑는다(결함 중심 기준 무작위 이동).
  - 검은 영역: 허용 범위 가운데 위치 창의 검은 비율(`steel_mask.csv` RLE) `dark_center`. 10% 초과면 `keep = False`(K1'). 학습 때 뽑은 위치가 10%를 넘으면 다시 뽑고, 5번 실패하면 가운데 위치를 쓴다(crop_loader).
- cap ∈ {3, 4, 6}마다 계산해 `crops_cap{3,4,6}.npz`에 저장한다(S4). 상한은 class 공통 값으로 파일마다 하나. class별로 다른 상한은 학습 때 class마다 파일을 골라 조합한다.

### crops.py — 넓은 결함 창 후보 (S7, SOP 2단계 4번 L2·T1')
- `L > 256`(곧 `w+32 > 256`, 가로 폭이 넓은 결함): z = 2, bucket 0, 원본 창 256×256. cap과 무관하므로 `wide_windows.npz` 하나에 저장한다.
- 후보: x0 = 0, 64, …, 1344 중 창 가운데(x0+128)가 결함 bbox 가로 범위 안에 드는 것. y0 = 0(높이가 256).
- 조건 1 경계: 중심 결함을 뺀 모든 결함(class 무관, `tail` 무관) 중 창과 겹치는 것은 bbox가 창 안에 다 들어와야 한다.
- 조건 2 검은 영역: 창의 검은 비율 ≤ 10%.
- 두 조건을 다 만족하는 후보만 쓴다. 하나도 없으면 조건 2만 만족하는 후보를 쓰고 `boundary_ok = False`로 표시한다. 그것도 없으면 그 결함은 `keep = False`.
- 학습 때 후보 가중치 = `1 − dark`(검은 영역이 적을수록 높음)로 뽑는다.

### crops.py — 겹침 무리 (S6)
- 같은 이미지·같은 class의 일반 결함 crop끼리, 허용 범위 가운데 위치 창의 IoU ≥ 0.5이면 잇는다. 이어진 성분 크기 = `overlap_k`.
- 넓은 결함끼리는 후보 창 중 어느 한 쌍이라도 IoU ≥ 0.5이면 잇는다. 일반 결함과 넓은 결함은 잇지 않는다(창 크기가 달라 IoU가 낮음).
- 합치지 않는다. `overlap_k`는 가중치에만 쓴다.

### holdout.py (S5 V5, SOP 2단계 8번)
- 대상 이미지: 중심 결함이 하나 이상 있는 train 결함 이미지.
- 이미지의 기준 class = 중심 결함이 가장 많은 class(같으면 작은 class 번호).
- class마다 `n_val = max(15, ceil(0.05 × 그 class 기준 이미지 수))`를 seed 42로 뽑는다. 이미지 하나는 train 또는 val 하나에만 속한다.
- `holdout.csv`: image_id, class_basis, split.

### sampling.py (SOP 2단계 7번, S6)
- class 몫 ∝ √(그 class train 중심 결함 수), 합 1.
- class 안: 각 crop의 `1 / overlap_k`에 비례, 합 = class 몫.
- train이고 `keep`인 crop만 가중치 > 0. val crop과 `keep = False`는 0.
- cap 파일마다 따로 계산한다(일반 결함의 겹침은 cap에 따라 달라짐).

### crop_loader.py (CASDA-005가 쓰는 잘라내기)
- 입력: crop 행 하나, cap 파일, `defects.csv`(이미지별), 원본 이미지, 강판 mask, rng.
- 창 위치를 뽑고(일반: 허용 범위 균등, 넓은 결함: 후보 가중), 원본 창을 bucket 크기로 `cv2.INTER_CUBIC` 확대한다(학습 crop은 확대가 설계다. 3단계 생성 뒤에는 축소만 한다).
- 힌트 mask: 창 안의 같은 class 결함 전부(`tail=low` 포함, S5), 팽창 없음. `cv2.INTER_NEAREST`.
- loss 0 영역: 창 안의 다른 class 결함과 그 띠(8px, 원본 px에서 만든 뒤 확대). 힌트에는 넣지 않는다.
- 영역 표시: 안(힌트 mask) / 띠(힌트 mask의 8px 띠) / 바깥, 그리고 loss 0 영역. loss 계산(1 : 0.5 : 0.1, max-pool)은 CASDA-005.
- 뒤집기(좌우·상하)는 CASDA-005 학습 루프에서 한다.
- prompt는 만들지 않고 필요한 값(leaf 대표 subtype, class, `bg_g{label_c}`, z)을 돌려준다(S8).

## 3. scripts/stage2_prepare.py
- 단계: `holdout` → `crops`(cap 3·4·6) → `wide` → `weights`. stage1과 같은 건너뛰기·`--force`·`--limit`(결함 이미지 N장)·`--only`.
- `summary.json`: 단계별 개수·시간, class별 중심 결함 수, `keep=False` 수(검은 영역, 넓은 결함 후보 없음), `boundary_ok=False` 수, bucket별 crop 수, cap별 `overlap_k > 1` crop 수, class별 val 이미지 수.

## 4. 테스트
- `test_crops.py`(합성): 창이 상자를 덮음(모든 bucket 방향), z 상한 적용, L=256 경계(일반), L=257(넓은 결함), 이미지 가장자리 결함의 허용 범위 자르기, 검은 영역 10% 초과 제외, 넓은 결함 후보의 경계 조건(다른 결함이 창 경계에 걸리면 제외)과 대체(`boundary_ok=False`), 겹침 무리 k(사슬 연결 포함).
- `test_holdout.py`: class별 최소 15장, 5% 올림, 이미지 중복 없음, 기준 class(다수 class, 동률은 작은 번호).
- `test_sampling.py`: class 몫 ∝ √n, class 안 1/k 비례, val·keep=False 가중치 0, 합 1.
- `test_crop_loader.py`: 출력 크기 = bucket, 힌트에 같은 class만·팽창 없음, 다른 class 영역이 loss 0, 넓은 결함 후보 가중 뽑기, 검은 영역 재추첨.
- `test_contract.py`: stage2 smoke 출력 키·shape·dtype, `defect_id`가 중심 결함과 1:1, train/val 이미지 겹침 없음, 가중치 합 1.
- smoke: `--limit 200`(stage1 smoke 출력 위에서).
- 전체 로컬 실행 1회(`OUT=tools/validation/out/casda002_full`): summary 수치를 evidence에 기록. 넓은 결함 1,161개(C3 863 / C4 298), 창 후보 0개인 넓은 결함 0개(검은 영역 조건 적용 전). 참고값(약식 계산, 상한 4, 넓은 결함 제외): 겹침 IoU ≥ 0.5 crop C1 72 / C2 0 / C3 190 / C4 4. 전체 중심 결함 13,606(C1 2,071 / C2 218 / C3 9,993 / C4 1,324) = crop 행 수.

## 5. 범위 밖
- loss 계산, 학습 루프, 뒤집기, 조기 종료, checkpoint, L4 측정(CASDA-005).
- class별 상한 선택(CASDA-006).
