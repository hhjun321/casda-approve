# CASDA-003-T2 리뷰 (1차)
대상: master..f691f5f (66585fa, eff99a3) | 판정: 통과

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
|---|---|---|---|---|
| 1 | 낮음 | casda/hierarchy.py:100-101, tests/test_hierarchy.py:108 | class 안 표준화를 검증하는 테스트가 없다. 표준화를 빼면 전체 데이터에서 leaf 69건이 달라진다. 현재 구현은 맞다 | 12 passed (못 잡음) |
| 2 | 낮음 | casda/hierarchy.py:62 | aspect Otsu를 log 없이 구해도 단위 테스트가 통과한다. 전체 실행의 `expected_check.subtype_cuts` 대조로만 드러난다(추정: 이 변형의 전체 실행은 하지 않음) | 12 passed (못 잡음) |

## 근거
- 독립 재계산(자체 Otsu, 자체 leaf 합치기):
  - 기준값 aspect/solidity: C1 2.8870/0.8708, C3 4.6347/0.8373, C4 2.3040/0.8269 일치. C2 aspect 10.3923 일치.
  - C2 solidity는 자체 Otsu가 0.86159, 산출물이 0.86046(skimage)으로 빈 히스토그램 bin 때문에 동률인 구간의 선택 차이다. 이 때문에 subtype 2건(`5238bc100.jpg_2_4`(low), `a44dd8116.jpg_2_2`)이 갈린다. 구현은 plan의 `skimage.filters.threshold_otsu`를 따르고 기대값 0.860±0.01 안이다. 지적 아님.
  - leaf: 산출물의 subtype을 쓰지 않고 자체 판정값을 썼는데도 leaf 불일치 0, `hierarchy.csv` 63행 전부 일치(`merged_from` 포함). 위 2건은 leaf 결과를 바꾸지 않았다.
  - 같은 class·bg 그룹 안 20 미만 leaf 없음. class별 leaf 수 C1 13, C2 6, C3 26, C4 18.
- 깨뜨려 확인(복사본):

| 변형 | 결과 |
|---|---|
| subtype 판정 순서 뒤집기 | 1 failed |
| 기준값에 `low` 포함 | 1 failed |
| leaf 기준 20 → 19, 20 → 21 | 각 1 failed |
| `low` leaf -1 → 0 | 1 failed |
| 가장 가까운 leaf → 가장 먼 leaf | 1 failed |

- 엣지: 결함이 전부 `low`인 입력은 leaf -1, 표 0행으로 끝난다(직접 실행).
- `merged_from` 해석(합친 leaf만 대표를 포함해 전부 기록, 합치지 않은 leaf는 빈 문자열): contract의 "`c{c}_g{g}_{subtype}`를 `;`로 이음", plan의 "합쳐진 원래 leaf"와 모순 없음. 빈 문자열 규칙은 contract에 명시가 없다.
- `merged_leaves`는 흡수된 원래 leaf 수로 센다. 전체 출력에서는 합친 결과 행 수와 같은 12이고, smoke에서는 흡수 7, 행 6으로 다르다. plan의 "합친 leaf 수"는 두 뜻이 가능하다.
- 테스트 commit 66585fa가 구현 eff99a3보다 먼저다. spec 불일치 없음.
