# CASDA-003-T3 리뷰 (2차)
대상: master..7e197da (1f8595e, ca97bb9, f691f5f, 7e197da) | 판정: 통과 (1차: 조건부)

## 2차 확인
- 대상: `git diff f691f5f 7e197da`. 지적 1(중간)만 다시 봤다.
- 지적 1 해결: `evidence/20261230_01/CASDA-003-run.md` 전체 실행 표에 leaf 수 열이 추가됐다. C1 13, C2 6, C3 26, C4 18이며 전체 출력 `hierarchy.csv`를 `class_id`로 센 값(합 63)과 같다.
- 다른 변경 없음: 파일 1개, 표 6행(+6 -6). 기존 열의 값은 그대로다. 코드·테스트 변경이 없어 pytest는 다시 돌리지 않았다.
- 2차 신규: 없음.

## 1차 (master..f691f5f, 판정: 조건부)

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
|---|---|---|---|---|
| 1 | 중간 (2차에서 해결) | evidence/20261230_01/CASDA-003-run.md:9-18 | tasks T3 완료 기준 "class별 남은 그룹 수·leaf 수를 evidence 요약에 기록" 중 class별 leaf 수가 없다(전체 합 63만 있음). 재현: `hierarchy.csv`를 `class_id`로 세면 C1 13, C2 6, C3 26, C4 18. 수정: 전체 실행 표에 leaf 열을 더하고 이 값을 적는다. 코드 변경은 필요 없다 | - |
| 2 | 낮음 | scripts/stage1_prepare.py:104-129 | `hierarchy_summary`의 수치와 `subtype_check`의 허용 오차(±0.01)를 검사하는 테스트가 없다. 계약 테스트는 키만 본다. 전체 출력의 값은 직접 대조해 맞다 | 실행하지 않음 |
| 3 | 낮음 | scripts/stage1_prepare.py:163 | `--limit` 섞임 방지는 같은 단계의 이전 기록만 본다. smoke 입력에 `--only hierarchy`를 `--limit` 없이 처음 실행하면 limit null로 기록되고 대조한다(추정: 코드 확인만). 기존 단계와 같은 방식이다 | - |
| 4 | 낮음 | scripts/stage1_prepare.py:92-99 | `--force` 재실행이 중간에 끊기면 이전 `hierarchy.csv`가 남아 다음 실행이 새 파일과 옛 파일이 섞인 상태를 건너뛸 수 있다(추정: 코드 확인만) | - |

## 근거 (1차)
- `--limit 200` smoke(저장소 밖 새 임시 폴더): 6단계 done, hierarchy 입력 614, leaf 10, 합친 leaf 7, `subtype_cuts` null. 남은/합친 그룹 C1 1/7, C2 1/3, C3 3/6, C4 1/5. run.md와 같다.
- `test_contract.py`: smoke 출력 10 passed. 전체 pytest는 smoke 출력 45 passed, 전체 출력 45 passed.
- 전체 출력: 기준값 C1 2.8870/0.8708, C2 10.3923/0.8605, C3 4.6347/0.8373, C4 2.3040/0.8269, `subtype_cuts.match=true`, `match=true`.
- 전체 `--only hierarchy` 재실행(입력 복사본): 산출물 5개가 기존 전체 출력과 같다.
- 깨뜨려 확인(복사본): 진입점에서 footprint/ring을 바꿔 저장 → `test_defect_cells_npz` 1 failed.
- 기존 단계: `run_*`와 `expected_check` 함수는 변경 없음. `summary.json`에 키만 늘었다.
- 노트북: JSON 로드와 코드 셀 compile 확인(`nbformat` 스키마 검증은 미확인, Colab 실행 미확인).
- "기존 산출물 sha256 불변"(run.md): 실행 전 해시가 없어 미확인. 수정 시각은 hierarchy 실행(09:03) 전 그대로다.
- 리뷰 뒤 작업 트리: CASDA-003/impl worktree는 변경 없음(1차 시점 f691f5f). main 체크아웃의 `ok.sh`, `ledger.jsonl` 상태는 리뷰 시작 때와 같다.
- 테스트 commit 1f8595e가 구현 ca97bb9보다 먼저다. tasks 밖 변경 없음(run.md는 evidence). spec·plan·contract 불일치 없음(지적 1은 tasks 완료 기준 미충족).
