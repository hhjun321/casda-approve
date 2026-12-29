# CASDA-002 데이터 계약 — `$OUT/stage1/`

모든 이미지 좌표는 원본 256×1600 기준, x는 열, y는 행. RLE는 Severstal 형식(column-major, 1-based, 공백 구분).

## defects.csv (결함 하나당 한 줄)
| 컬럼 | 타입 | 뜻 |
| --- | --- | --- |
| defect_id | str | `{image_id}_{class_id}_{k}` (k = 연결성분 번호, 1부터) |
| image_id | str | 예: `0002cc93b.jpg` |
| class_id | int | 1~4 |
| x, y, w, h | int | bbox |
| area | int | 픽셀 수 |
| rle | str | 이 성분만의 RLE (이미지 전체 좌표) |
| tail | str | `none` / `low` / `high` |
| aspect | float | 주축/부축 길이 비 (≥1) |
| solidity | float | 면적 / 볼록 껍질 면적 |

## steel_mask.csv (이미지 하나당 한 줄: train 결함 이미지 + clean)
| 컬럼 | 타입 | 뜻 |
| --- | --- | --- |
| image_id | str | |
| kind | str | `defect` / `clean` |
| dark_rle | str | 검은 영역 RLE (없으면 빈 문자열) |
| dark_frac | float | 검은 영역 비율 |

## cells.npz
| 키 | shape / dtype | 뜻 |
| --- | --- | --- |
| image_id | (N,) str | steel_mask.csv와 같은 순서 |
| kind | (N,) str | `defect` / `clean` |
| feats | (N, 100, 5) float32 | 특징 순서: local_variance, edge_density, texture_entropy, frequency_energy, orientation_consistency |
| dark | (N, 100) float32 | 셀별 검은 비율 |
| defect | (N, 100) bool | 셀에 결함 픽셀이 있음 |
| keys | (N, 100) int16 | 셀 키 0..242 |

## cell_edges.json
```json
{"features": ["local_variance", "edge_density", "texture_entropy", "frequency_energy", "orientation_consistency"],
 "edges": {"local_variance": [t1, t2], "...": [t1, t2]},
 "source": "clean cells with dark < 0.5", "n_cells": 0}
```

## empty_dist.npz
| 키 | shape / dtype | 뜻 |
| --- | --- | --- |
| metrics | (4,) str | `mean`, `grad`, `lstd`, `ks` |
| real_c{1..4} | (n_c, 4) float32 | 실제 결함 지표 |
| empty_c{1..4} | (n_c, 4) float32 | 같은 mask를 clean에 얹은 지표 |
| defect_id_c{1..4} | (n_c,) str | 표본 결함 id |

## groups_preview/
- `K{8,10,12}.png`: 그룹마다 한 줄(clean 4장 + 결함 4장), 줄 머리에 그룹 번호·이미지 수·결함 이미지 비율.
- `K{8,10,12}.npz`: `image_id` (N,) str, `label` (N,) int16 — cells.npz와 같은 순서.
- `summary.csv`: K, group, n_images, defect_share, n_c1, n_c2, n_c3, n_c4.

## summary.json
단계별 입력/출력 개수, 소요 시간(초), 기대값 대조 결과(`defects` 13,608개와 class별 하한), 실행 옵션.
