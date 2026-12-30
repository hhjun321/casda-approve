# CASDA-003-T1 리뷰 (1차)
대상: master..f691f5f (148bdf4, 2686cac) | 판정: 통과

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
|---|---|---|---|---|
| 1 | 낮음 | tests/test_hierarchy.py:64 (casda/hierarchy.py:50-51) | `receiver_original_center` 테스트가 받는 쪽 중심을 구성원 평균으로 갱신하는 변형을 잡지 못한다. 현재 구현은 plan대로 원래 중심을 쓴다. 갱신하면 결과가 달라지는 배치를 테스트에 넣으면 된다 | 12 passed (못 잡음) |
| 2 | 낮음 | casda/hierarchy.py:49 | "가장 작은 그룹부터" 합치는 순서를 검증하는 테스트가 없다. "30 미만인 첫 그룹"으로 바꿔도 통과한다 | 12 passed (못 잡음) |

## 근거
- pytest(f691f5f의 `git archive` 복사본): smoke 출력 없이 35 passed, 1 skipped. 새 `--limit 200` smoke 출력 45 passed. 전체 출력 45 passed.
- 독립 재계산(hierarchy.py 미사용, 전체 13,876 결함):
  - footprint/ring 셀 교차 브루트포스 불일치 0. RLE 픽셀 셀이 footprint 밖인 결함 0.
  - 경계: bbox 시작이 64 배수 4,706건, 끝이 64 배수 5,120건, 이미지 가장자리 접촉 6,805건, ring이 빈 결함 15건 모두 일치.
  - 손 계산 예: `0002cc93b.jpg_1_1` bbox (350,63,19,40) → footprint 셀 5,30(2개), ring 7개. 저장값과 같다.
- 그룹 합치기: 히스토그램, 중심, 반복 합치기를 다시 계산해 `label_c1`~`c4` 전부 일치, `label`은 K10과 같다. 남은 그룹 수 C1 6, C2 3, C3 9, C4 7.
- 전체 입력(defects.csv, cells.npz, K10.npz)을 임시 폴더에 복사해 `--only hierarchy`를 다시 실행: 산출물 5개가 기존 전체 출력과 같다.
- 깨뜨려 확인(복사본):

| 변형 | 결과 |
|---|---|
| ring 8-이웃 → 4-이웃 | 2 failed |
| footprint 끝 `(y+h-1)` → `(y+h)` | 1 failed |
| 그룹 기준 30 → 29, 30 → 31 | 각 1 failed |
| 중심 거리 → 무작위 | 2 failed |

- 엣지: class 결함 0(전부 -1)과 그룹 하나만 남는 경우는 단위 테스트가 확인한다.
- 테스트 commit 148bdf4가 구현 2686cac보다 먼저다. tasks 밖 변경 없음. spec 불일치 없음.
