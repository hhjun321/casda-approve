# CASDA-003 데이터 계약 — `$OUT/stage1/` 추가 산출물

모든 `defect_id` 배열은 `defects.csv` 행 순서와 같다. 모든 `image_id` 배열은 `cells.npz` 순서와 같다.

## defect_cells.npz
| 키 | shape / dtype | 뜻 |
| --- | --- | --- |
| defect_id | (N,) str | 결함 id |
| footprint | (N,100) bool | bbox가 걸친 셀(행 우선 4×25) |
| ring | (N,100) bool | footprint 바깥 한 겹(8-이웃), footprint와 겹치지 않음 |

## bg_groups.npz
| 키 | shape / dtype | 뜻 |
| --- | --- | --- |
| image_id | (M,) str | 이미지 id |
| label | (M,) int16 | K=10 그룹(0..9), `groups_preview/K10.npz`와 같음 |
| label_c1 … label_c4 | (M,) int16 | class별 합친 뒤 그룹 번호(0..9 중 남은 것), class 결함 없는 이미지는 -1 |

## defect_leaf.npz
| 키 | shape / dtype | 뜻 |
| --- | --- | --- |
| defect_id | (N,) str | 결함 id |
| subtype | (N,) int8 | 0 linear_scratch, 1 irregular, 2 compact_blob (`low` 결함 포함 전부 판정) |
| leaf | (N,) int16 | `hierarchy.csv`의 leaf, `low` 결함은 -1 |

## hierarchy.csv
leaf, class_id, bg_group, subtype(대표, 이름), n_masks, merged_from(`c{c}_g{g}_{subtype}`를 `;`로 이음)
- n_masks 합 = `leaf >= 0` 결함 수. 같은 class·bg_group 안에서 n_masks < 20인 leaf는 그 class·bg_group의 유일한 leaf일 때만.

## subtype_cuts.json
`{"1": {"aspect": float, "solidity": float}, … "4": …}` — aspect는 원래 단위(exp 적용 뒤), Otsu는 log(aspect)에서 구함.

## summary.json 추가
`stages.hierarchy`(기존 형식), `expected_check.subtype_cuts`(기대값, 실제, match), `hierarchy`(class별 남은 그룹 수·합친 그룹 수, leaf 수, 합친 leaf 수).
