# CASDA-002-T3 리뷰 (1차)
대상: `master...CASDA-002/impl` (끝 commit 296d1d0) | 판정: 통과

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
| --- | --- | --- | --- | --- |
| 1 | 낮음 | `casda/empty_dist.py:15`, `tests/test_empty_dist.py` | 띠에서 mask를 빼는 동작(plan: dilation − mask)을 잡는 테스트가 없다 | `& ~mask` 제거 → 23 passed |
| 2 | 낮음 | `casda/groups.py:44`, `tests/test_groups.py` | 히스토그램 sqrt(plan·SOP)를 잡는 테스트가 없다 | `np.sqrt` 제거 → 23 passed |
| 3 | 낮음 | `casda/groups.py:51`, `tests/test_groups.py:36` | 라벨과 `image_id`의 순서 대응을 검사하지 않는다(길이와 `image_id`만 검사). 구현은 올바르다. 제안: 두 무리의 셀 키를 다르게 준 합성 데이터로 라벨 대응 확인 | `label[::-1]` 저장 → 23 passed |
| 4 | 낮음 | `casda/groups.py:19-25` | 유효 셀(검지 않고 결함 없음)이 하나도 없는 이미지는 0 벡터로 KMeans에 들어간다. smoke 400장 중 1장(defect). plan·contract에 처리 규정이 없으므로 CASDA-003에서 그룹을 읽을 때 참고 | 해당 없음 |

## 근거
- `test_empty_dist.py`, `test_groups.py` 통과. 합성 데이터에서 실제 결함 지표가 빈 경우보다 크다. K별 라벨 길이 = 이미지 수.
- `--limit 200` smoke: empty 입력 614, 출력 460. groups 입력 400, 그룹 30개. `test_contract.py` 통과(지표 유한값).
- smoke의 `K8.png`를 열어 확인: 8줄, 줄 머리에 그룹 번호·이미지 수·결함 비율, clean 4장 + 결함 4장.
- 전체 결함 중 면적 5,000px 초과분에서 띠가 비는 경우 0건(NaN 위험 없음).
- 테스트 commit ed6c269 → 구현 e4127c2.
- 전체 데이터의 empty·groups 단계는 실행하지 않았다(plan상 Colab).

## 깨뜨려 확인
| 바꾼 것 | 결과 |
| --- | --- |
| empty의 `tail != low` 필터 제거 | `test_real_defect_scores_above_empty` 실패 |
| ks 지표를 0으로 | `test_real_defect_scores_above_empty` 실패 |
| groups의 `tail != low` 필터 제거 | `test_groups_outputs` 실패 |
| 띠 mask 제외 / sqrt / 라벨 순서 | 통과함 (지적 1~3) |

## spec 불일치
없음.
