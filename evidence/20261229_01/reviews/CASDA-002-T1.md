# CASDA-002-T1 리뷰 (1차)
대상: `master...CASDA-002/impl` (끝 commit 296d1d0) | 판정: 통과

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
| --- | --- | --- | --- | --- |
| - | - | - | 중간 이상 지적 없음. 사소한 지적도 없음 | - |

## 근거
실행 위치는 `git archive CASDA-002/impl`로 푼 저장소 밖 임시 복사본이다. 작업 트리는 바꾸지 않았다.

- `python -m pytest -q`: 23 passed, 1 skipped (contract 검사). `CASDA_SMOKE_OUT` 지정 시 29 passed.
- 전체 데이터 `stage1_prepare.py --only defects` (241.7초): 입력 4,666장, 결함 13,876개, `tail != low` 13,606개, C1 2,071 / C2 218 / C3 9,993 / C4 1,324, 하한 171.0750 / 413.1428 / 97.1378 / 141.6187, `match=true`.
- 추가 대조(전체 4,958 class 행): class 행마다 성분 RLE 합집합이 원본 RLE와 일치(불일치 0). `defect_id` 중복 없음, NaN 0, aspect 1.0~69.26, solidity 0.175~1.0. 여러 class를 가진 이미지 290장.
- 테스트 commit 순서: 71f24cc → 2c115a2, 정정 C1은 584f048 → 802cffa (테스트 먼저).

## 깨뜨려 확인 (모두 테스트 실패)
| 바꾼 것 | 실패 수 |
| --- | --- |
| RLE encode를 row-major로 | 6 |
| RLE decode를 row-major로 | 7 |
| RLE decode 시작 위치를 0-based로 | 5 |
| 8-연결 → 4-연결 | 1 (`test_diagonal_touch_is_one_component`) |
| `ddof=1` → `ddof=0` | 1 (`test_tail_marks_extremes_per_class`) |
| train split 필터 제거 | 1 (`test_extract_uses_train_split_only`) |

## spec 불일치
없음.
