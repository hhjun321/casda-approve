# CASDA-003 plan — 1단계 마무리 (bg 그룹 확정, subtype, 계층 표, 결함별 셀)

- 근거: `work/CASDA-003/spec.md`(승인 2026-12-30T08:39:06+0900), `CASDA_개선_SOP.md` 1단계 6~8·10번
- 데이터 계약: `work/CASDA-003/contract.md`
- 입력: CASDA-002 산출물 `$OUT/stage1/` (`defects.csv`, `cells.npz`, `groups_preview/K10.npz`)

## 1. 파일 구성

```
casda/hierarchy.py          # 새 모듈: 결함별 셀, bg 그룹 확정, subtype, leaf
scripts/stage1_prepare.py   # 단계 `hierarchy` 추가 (groups 다음)
notebooks/01_stage1.ipynb   # 출력 확인 셀에 새 산출물 5개 추가
tests/test_hierarchy.py     # 새 단위 테스트
tests/test_contract.py      # 새 산출물 계약 검사 추가
```

새 의존성 없음(numpy, pandas, scikit-image, scikit-learn 범위).

## 2. 모듈별 동작 (`casda/hierarchy.py`)

### 공통
- 대상 결함: `defects.csv`의 `tail != "low"`. 산출물 배열은 `defects.csv` 전체 순서를 따르고, `low` 결함은 `leaf = -1`.
- 결함의 bg 그룹 = 그 결함 이미지의 그룹(이미지 단위).
- `K_FINAL = 10`.

### defect_cells (R1)
- 셀 격자: 64px, 4×25, 행 우선(`r*25 + c`), `cells.npz`와 같다.
- footprint: bbox(`x, y, w, h`)가 걸친 셀. 행 `y//64 .. (y+h-1)//64`, 열 `x//64 .. (x+w-1)//64`.
- ring: footprint를 셀 단위 8-이웃으로 한 겹 넓힌 것 − footprint. 이미지 밖은 자른다.
- 계산은 벡터화(결함 수 × 100 bool).

### final_groups (R7, R9)
- `groups_preview/K10.npz`의 `label`을 그대로 쓴다(KMeans 재실행 없음). `label`은 KMeans 결과 그대로 저장한다.
- 그룹 중심 = 그룹에 속한 이미지 히스토그램(`groups.histograms` → sqrt)의 평균. KMeans 수렴 중심과 같다.
- class c마다:
  - 그룹별 class c 결함 이미지 수를 센다. 0인 그룹은 class c에 없는 그룹이다.
  - 가장 작은 그룹이 30장 미만이면, 남은 그룹 중 중심 거리(유클리드)가 가장 가까운 그룹에 합친다. 합친 그룹의 번호는 받는 쪽 번호를 쓰고, 중심은 받는 쪽 원래 중심을 쓴다. 30장 미만이 없거나 그룹이 하나 남을 때까지 반복한다.
  - `label_c{c}`: class c 결함 이미지는 합친 뒤 그룹 번호, 그 밖의 이미지(clean 포함)는 -1.
- clean 이미지의 class c 배경 자격은 3단계가 정한다: clean의 `label`이 class c에 남은 그룹(`label_c{c}`에 나오는 번호)에 들 때만. 합쳐져 사라진 그룹(예: 깨끗한 마름모 무늬 g3)의 clean은 class c 배경이 아니다. SOP "결함 이미지가 거의 없는 그룹은 배경으로 쓰이지 않는다"와 같은 뜻.

### subtypes (V2)
- class마다 `log(aspect)`와 `solidity`에 `skimage.filters.threshold_otsu`.
- 판정: `aspect > exp(기준)` → 0 `linear_scratch`, 아니고 `solidity < 기준` → 1 `irregular`, 나머지 → 2 `compact_blob`.
- 기대값(전체 로컬 `defects.csv`에서 미리 계산, SOP와 같음): C1 aspect 2.89 / solidity 0.871, C2 10.39 / 0.860, C3 4.63 / 0.837, C4 2.30 / 0.827 (±0.01).

### leaves (R10, SOP 1단계 8번)
- 처음 leaf = (class, `label_c{c}` 그룹, subtype).
- 같은 class·그룹 안에서 가장 작은 leaf가 20개 미만이면, 같은 class·그룹 안의 다른 leaf 중 subtype 특징 중심 거리가 가장 가까운 leaf에 합친다. 특징은 `(log aspect, solidity)`를 class 안 결함 전체의 평균·표준편차로 표준화한 것. 합친 leaf의 중심은 합친 결함 전체로 다시 계산한다. 20개 미만이 없거나 leaf가 하나 남을 때까지 반복한다.
- class·그룹의 mask 전체가 20개 미만이면 leaf 하나로 둔다(위 반복의 결과와 같다).
- leaf 번호: (class, 그룹, 대표 subtype) 순으로 정렬해 0부터. 대표 subtype = 합친 leaf 중 결함이 가장 많은 원래 subtype.
- `merged_from`: 합쳐진 원래 leaf를 `c{c}_g{g}_{subtype이름}`을 `;`로 이은 문자열.

## 3. `scripts/stage1_prepare.py`
- 단계 `hierarchy` 추가: `defects` → `steel` → `cells` → `empty` → `groups` → `hierarchy`.
- 입력: `defects.csv`, `cells.npz`, `groups_preview/K10.npz`. 산출물 5개를 쓰고 `hierarchy.csv`를 마지막에 써서 완료 표시로 쓴다.
- `summary.json`에 추가: class별 남은 그룹 수와 합친 그룹 수, leaf 수, 합친 leaf 수, subtype 기준값 대조(`expected_check.subtype_cuts`, `--limit` 실행은 null).
- 기존 단계 동작은 바꾸지 않는다.

## 4. 테스트
- `test_hierarchy.py`(합성 데이터):
  - footprint/ring: 이미지 모서리 bbox(ring이 잘림), 셀 경계에 정확히 걸친 bbox(64의 배수), 한 셀 안 작은 bbox.
  - 그룹 합치기: 30장 미만 그룹이 가장 가까운 중심 쪽으로 합쳐짐, 연쇄 합치기, 그룹 하나만 남는 경우, class 결함 없는 이미지는 -1.
  - subtype: 두 봉우리 분포에서 Otsu 기준이 사이에 오고 판정 순서(aspect 먼저)가 지켜짐.
  - leaf: 20개 미만 leaf가 가장 가까운 leaf에 합쳐짐, 반복 합치기, 전체 20개 미만은 leaf 하나, `low` 결함은 -1.
- `test_contract.py`: smoke 출력에서 새 산출물 5개의 키·shape·dtype, `defect_id` 순서가 `defects.csv`와 같음, `hierarchy.csv` n_masks 합 = `leaf >= 0` 결함 수.
- smoke: `--limit 200`으로 전체 단계.
- 전체 로컬 실행 1회(`hierarchy`만, 기존 `tools/validation/out/casda002_full/` 재사용): subtype 기준값 대조, class별 그룹 수·leaf 수 기록. 요약만 `evidence/<회차>/`.

## 5. 범위 밖
- 2단계 class별 줌 상한, crop, prompt 생성(토큰 `bg_g{n}`은 2단계에서 `label_c{c}` 번호로 만든다).
- 3단계 배경 후보 풀.
