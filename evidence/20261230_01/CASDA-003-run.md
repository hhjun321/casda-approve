# CASDA-003 실행 요약 (회차 20261230_01)

## smoke (`--limit 200`, 전체 단계, TEMP 새 폴더)
- 6단계 모두 done. hierarchy: 입력 결함 614, leaf 10, 합친 leaf 7.
- class별 (남은 그룹 / 합친 그룹): C1 1/7, C2 1/3, C3 3/6, C4 1/5.
- `expected_check.subtype_cuts`: null (`--limit` 실행).

## 전체 실행 (`--only hierarchy`, `tools/validation/out/casda002_full`)
- 입력 결함 13,876(`tail != low` 13,606), leaf 63, 합친 leaf 12(다른 leaf에 흡수된 원래 leaf 수), 51.7초.
- 기존 산출물 파일은 `summary.json`(갱신 대상) 외에 sha256 불변.
- `expected_check.match=true`, `expected_check.subtype_cuts.match=true`

| class | aspect 실제 / 기대 | solidity 실제 / 기대 | 남은 그룹 | 합친 그룹 | leaf 수 |
| --- | --- | --- | --- | --- | --- |
| C1 | 2.8869802814215393 / 2.89 | 0.8707827925831042 / 0.871 | 6 | 4 | 13 |
| C2 | 10.392274540212778 / 10.39 | 0.8604636207031031 / 0.860 | 3 | 6 | 6 |
| C3 | 4.6347053994680065 / 4.63 | 0.8372595715198102 / 0.837 | 9 | 1 | 26 |
| C4 | 2.3039591376683095 / 2.30 | 0.8268576877393681 / 0.827 | 7 | 3 | 18 |

## pytest
- smoke 출력 대상(`CASDA_SMOKE_OUT`): 45 passed.
- 전체 출력 대상: 45 passed.

## 깨뜨려 확인 (임시 변경 후 원복)
| 깨뜨린 것 | 실패한 테스트 |
| --- | --- |
| ring 8-이웃 → 4-이웃 | `test_defect_cells_small_bbox`, `test_defect_cells_clipped_at_image_corner` |
| 합치기 기준 30 → 29 | `test_small_group_merges_into_nearest_center` |
| 중심 거리 → 무작위 | `test_small_group_merges_into_nearest_center` |
| subtype 판정 순서(aspect 먼저) 뒤집기 | `test_subtypes_otsu_and_order` |
| leaf 기준 20 → 19 | `test_small_leaf_merges_into_nearest` |
| leaf 기준 20 → 21 | `test_leaf_of_20_stays` |
| `low` 결함 -1 → 0 | `test_small_leaf_merges_into_nearest` |

## 해석한 점
- `merged_from`: 합쳐진 leaf는 구성하는 원래 leaf를 전부(대표 포함) 적고, 합치지 않은 leaf는 빈 문자열.
- subtype Otsu 기준값은 `tail != low` 결함에서 구하고, 판정은 `low` 포함 전부에 적용.
