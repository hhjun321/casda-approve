# CASDA-003 1단계 마무리: bg 그룹 확정, subtype, 계층 표, 결함별 셀 (spec)

- 작성일: 2026-12-30
- 단계: spec (grilling 완료, 승인 대기)
- 근거: `CASDA_개선_SOP.md` 3장 1단계 6~8·10번, CASDA-002 산출물(`$OUT/stage1/`)
- 목적: CASDA-002가 만든 K 후보 중 하나로 bg 그룹을 확정하고, subtype·계층 표·결함별 셀을 만들어 2·3단계 입력을 완성한다.

## 사실 확인
- CASDA-002 전체 로컬 실행(`tools/validation/out/casda002_full/stage1/`): defects 13,606(match=true), groups 입력 10,568장.
- 마름모 무늬 재현(`약식검증_결과.md` 2026-12-30): K=10에서 깨끗한 마름모 무늬가 g3 하나로 모임(순도 96.4%, 결함 이미지 비율 2%). 얼룩진 마름모 무늬는 벗겨진 표면과 g8로 섞임. K=12에서는 마름모 무늬가 세 그룹으로 흩어짐.
- K=10 class별 결함 이미지 수의 최소 칸: C2 g6 0장. class 안 30장 미만 그룹은 합치기 대상.

## 결정
- R0 bg 그룹 방식: 개선 없이 CASDA-002 방식(64px 셀 키 히스토그램, sqrt, clean+결함 공동 KMeans)을 쓴다. 그룹 이름은 붙이지 않는다 (사용자, 2026-12-30).
- R1 결함별 셀: 결함마다 bbox를 덮는 셀(footprint)과 그 바깥 한 겹 셀(ring)을 만든다. 저장 포맷은 처리 효율 기준으로 정한다(사용자, 2026-12-30) → `defect_cells.npz`: `defect_id` (N,) str(defects.csv 순서), `footprint` (N,100) bool, `ring` (N,100) bool. 셀 순서는 cells.npz와 같은 행 우선 4×25. 고정 shape라 numpy 한 번에 읽고 이미지별 셀 특징과 바로 마스킹·인덱싱한다. CSV 문자열 목록이나 JSON은 파싱 비용이 들고, parquet은 새 의존성(pyarrow)이 든다.
- R3 prompt 토큰: 그룹 이름 대신 그룹 번호 토큰 `bg_g{n}`을 2단계 prompt의 `{bg 그룹}` 자리에 쓴다. SOP 수정함.
- R7 K: 10.
- R8 나머지 산출물(`$OUT/stage1/`, 큰 배열은 npz, 작은 표는 CSV·JSON):
  - `bg_groups.npz`: `image_id` (N,) str, `label` (N,) int16(K=10 군집 그대로), `label_c1`~`label_c4` (N,) int16(class별 30장 미만 그룹을 합친 라벨, 그 class 결함 이미지가 없는 이미지는 -1).
  - `defect_leaf.npz`: `defect_id` (N,) str(defects.csv 순서), `subtype` (N,) int8(0 linear_scratch, 1 irregular, 2 compact_blob), `leaf` (N,) int16.
  - `hierarchy.csv`: leaf, class, bg_group, subtype, n_masks, merged_from.
  - `subtype_cuts.json`: class별 log(aspect)·solidity Otsu 기준값.
- R9 30장 미만 그룹 합치기: 셀 키 히스토그램(sqrt) 공간의 KMeans 중심 사이 유클리드 거리로 가장 가까운 그룹에 합친다. 합친 뒤에도 30장 미만이면 반복한다.
- R10 20개 미만 leaf 합치기: 같은 class·bg 그룹 안에서 subtype 특징(log aspect, solidity, class 안에서 표준화) 중심 거리로 가장 가까운 leaf에 합친다. 20개 미만이면 반복한다. 그 class·bg 그룹 mask 전체가 20개 미만이면 leaf 하나로 둔다.
- 작은 작업 합치기: 적용하지 않음(산출물 스키마 추가).
