# CASDA-002-T4 리뷰 (1차)
대상: `master...CASDA-002/impl` (끝 commit 296d1d0) | 판정: 통과

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
| --- | --- | --- | --- | --- |
| 1 | 낮음 | `scripts/stage1_prepare.py:105-107` | 건너뛰기 판정이 파일 존재만 본다. `--force --only defects` 뒤의 하위 산출물이나, `--force` 전체 실행이 중간에 끊긴 뒤 남은 옛 하위 산출물은 다시 만들지 않고 건너뛴다. 코드나 입력이 바뀐 뒤에는 `--force`를 끝까지 실행해야 한다 | 코드 확인 (재현 안 함) |
| 2 | 낮음 | `scripts/stage1_prepare.py:105-107` | 건너뛰기·`--force`·`--limit` 혼입 방지에 자동 테스트가 없다. 동작은 수동으로 확인했다 | 수동 확인 |
| 3 | 낮음 | `tests/test_contract.py:73-81` | `summary.csv`의 `n_c1`~`n_c4`, `defect_share` 값은 검사하지 않는다 | smoke 출력의 `n_c1`을 999로 변조 → 6 passed |

## 근거
- `--limit 200` smoke 재실행(저장소 밖 임시 OUT): defects 200→614, steel 400, cells 40,000, empty 460, groups 30. 이 출력에 대해 `pytest` 29 passed(contract 6개 포함). 구현자의 smoke 요약 수치와 같다.
- 같은 OUT 재실행: 5단계 모두 `skipped`. `--force --only groups`: `done`. `--limit` 산출물 OUT에 전체 실행: `--limit 200로 만들었습니다` 오류로 중단.
- 노트북: JSON 파싱, `!`/`%` 줄을 뺀 코드 셀 문법 확인. Colab 실행은 미확인. `REPO_URL`과 Drive 경로는 사용자가 채워야 한다.
- 테스트 commit c2b1d48 → 구현 2703e87.
- tasks 밖 파일은 `evidence/20261229_01/CASDA-002-smoke.md` 하나이고 plan 3장이 요구한 기록이다.

## 깨뜨려 확인 (smoke 출력 변조)
| 바꾼 것 | 결과 |
| --- | --- |
| `area` 1행, `solidity` 컬럼 삭제, `dark_frac`, `keys` 1칸, `n_cells`, `real_c1` 1행 삭제, 라벨 길이, summary 단계 삭제, `defect` 플래그 전부 False | 각각 1 failed |
| `summary.csv`의 `n_c1` | 6 passed (지적 3) |

## spec 불일치
구현과 tasks·plan·contract 사이에는 없음.

문서 사이의 차이 1건(구현 책임 아님, 판정에 넣지 않음): `spec.md` Q1은 범위를 "SOP 1단계 1~5·9~10번"으로 적었고 SOP 10번의 저장 목록에 "결함별 ring 셀"이 있다. `spec.md` Q4 산출물, `plan.md`, `contract.md`에는 ring 셀이 없고 구현도 저장하지 않는다. CASDA-003에서 만들지 여부를 정해야 한다.
