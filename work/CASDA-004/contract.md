# CASDA-004 데이터 계약 — `$OUT/stage2/`

모든 crop 배열은 같은 행 순서: `defects.csv`에서 `tail != "low"`인 행의 순서(중심 결함 1:1). 좌표는 원본 px.

## holdout.csv
image_id, class_basis(1..4), split(`train`|`val`)

## crops_cap{3,4,6}.npz
| 키 | shape / dtype | 뜻 |
| --- | --- | --- |
| defect_id | (N,) str | 중심 결함 id |
| image_id | (N,) str | 이미지 |
| class_id | (N,) int8 | class |
| leaf | (N,) int16 | `defect_leaf.npz` leaf |
| subtype | (N,) int8 | leaf 대표 subtype(0 linear_scratch, 1 irregular, 2 compact_blob) |
| bg_group | (N,) int16 | 그 class의 `label_c{c}` |
| split | (N,) str | `train`|`val` (holdout.csv) |
| wide | (N,) bool | 넓은 결함(창 후보는 wide_windows.npz) |
| z | (N,) float32 | 배율(넓은 결함 2.0) |
| bucket | (N,) int8 | 0..6 |
| win_w, win_h | (N,) int16 | 원본 창 크기 |
| x_min, x_max, y_min, y_max | (N,) int16 | 창 왼쪽 위 허용 범위(넓은 결함 -1) |
| dark_center | (N,) float32 | 가운데 위치 창의 검은 비율(넓은 결함은 쓰는 후보 중 최소) |
| keep | (N,) bool | 학습 사용 가능 |
| overlap_k | (N,) int16 | 겹침 무리 크기(≥1) |
| weight | (N,) float32 | 샘플링 가중치(train·keep만 > 0, 합 1) |

## wide_windows.npz
| 키 | shape / dtype | 뜻 |
| --- | --- | --- |
| defect_id | (W,) str | 넓은 결함 id(crop 행 순서 유지) |
| ptr | (W+1,) int32 | 후보 구간 시작(CSR) |
| x0, y0 | (P,) int16 | 후보 창 왼쪽 위 |
| dark | (P,) float32 | 후보 창 검은 비율 |
| boundary_ok | (W,) bool | 경계 조건을 만족한 후보로만 구성됐는지 |

## summary.json
`stages`(단계별 status·seconds·input·output·limit), `counts`(class별 중심 결함, keep=False 사유별, boundary_ok=False, bucket별, cap별 overlap_k>1, class별 val 이미지), `options`.
