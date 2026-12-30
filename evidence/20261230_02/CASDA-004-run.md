# CASDA-004 T4 실행 요약 (회차 20261230_02)

## smoke (stage1 `--limit 200` → stage2 `--limit 200`, TEMP 새 폴더)
- stage2 4단계 done: holdout 이미지 200(val 48), crops 604행, wide 54개(후보 404), weights > 0 604행 중 464(cap 6).
- class별 중심 결함 C1 106 / C2 11 / C3 444 / C4 43, 넓은 결함 C3 44 / C4 10.
- boundary_ok=False C3 7 / C4 1, val 이미지 C1 15 / C2 7 / C3 15 / C4 11 (C2·C4는 기준 이미지 수가 15 이하).
- 재실행은 4단계 skipped, `--limit` 없이 같은 OUT 실행은 rc 1.

## 전체 실행 (`tools/validation/out/casda002_full`)
- holdout: 이미지 4,665(val 242), 0.5초. crops: 13,606행, 61.5초. wide: 1,161개(후보 7,523), 13.4초. weights: 0.2초.
- crop 13,606 (C1 2,071 / C2 218 / C3 9,993 / C4 1,324), 넓은 결함 1,161 (C3 863 / C4 298).
- val 이미지 C1 31 / C2 15 / C3 175 / C4 21. val crop C1 104 / C2 20 / C3 467 / C4 85. train/val 이미지 겹침 0.
- cap 3·4·6 weight 합 1 (float64 합산 0.9999999964456947 / 0.9999999978290361 / 0.9999999780084181).
- boundary_ok=False 165 (C3 144 / C4 21, 후보 0개 C4 1 포함).
- stage1 파일 sha256 불변.

| cap | keep=False 검은 영역 (C1/C2/C3/C4) | keep=False 후보 없음 | overlap_k>1 (C1/C2/C3/C4) | bucket 0..6 |
| --- | --- | --- | --- | --- |
| 3 | 41 / 6 / 318 / 6 | C4 1 | 409 / 10 / 577 / 36 | 1797, 2972, 6072, 820, 18, 1339, 588 |
| 4 | 20 / 6 / 295 / 7 | C4 1 | 82 / 8 / 334 / 22 | 2156, 2865, 5191, 1612, 5, 847, 930 |
| 6 | 16 / 6 / 259 / 6 | C4 1 | 26 / 8 / 247 / 10 | 3221, 2865, 3038, 3122, 5, 299, 1056 |

## pytest
- smoke 출력 대상(`CASDA_SMOKE_OUT`): 75 passed.
- 전체 출력 대상: 75 passed.

## 깨뜨려 확인 (`scripts/stage2_prepare.py` 임시 변경, smoke `--force`, 원복)
| 깨뜨린 것 | 실패한 테스트 |
| --- | --- |
| crop split을 전부 train | `test_crops_npz[3,4,6]` |
| weight 계산에서 keep 무시 | `test_crops_npz[3,4,6]` |
| subtype을 0 고정 | `test_crops_npz[3,4,6]` |
| wide_windows 결함 순서 뒤집기 | `test_wide_windows_npz` |

## 확인하지 않은 것
- `notebooks/02_stage2.ipynb`는 JSON 유효성만 확인, Colab에서 실행하지 않음.
