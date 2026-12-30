# CASDA-004-T4 리뷰 (1차)
대상: 8719783..09925b3 (브랜치 CASDA-004/impl2) | 판정: 통과

중간 이상 지적 0건, spec 불일치 없음.

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
| --- | --- | --- | --- | --- |
| 1 | 낮음 | scripts/stage2_prepare.py:159-160 | `--limit` 혼입 방지를 검사하는 자동 테스트가 없다. 동작은 직접 실행으로 확인(limit 200 산출물에 limit 없음·100이면 rc 1). 수정 제안: rc 확인 테스트 1개 | `if False:`로 바꿔도 test_contract 16 passed |
| 2 | 낮음 | scripts/stage2_prepare.py:154-165 | `--only crops --force`는 npz를 weight 없이 다시 쓰는데 summary의 `weights` 단계는 이전 `done` 기록이 남는다(코드 읽기, 실행 미확인). 다음 전체 실행에서 weights가 다시 돌아 복구된다. 또 limit 검사는 건너뛰는 단계에만 걸려, `--force --only`로 다른 limit을 섞는 것은 막지 않는다 | - |
| 3 | 낮음 | notebooks/02_stage2.ipynb:128 | CPU 단계인데 `"accelerator": "GPU"`(01_stage1과 같은 값). Colab 실행은 미확인 | - |
| 4 | 낮음 | work/CASDA-004/tasks.md (실행) | tasks는 implementer 하나, 브랜치 `CASDA-004/impl`인데 실제는 implementer 둘, 브랜치 `impl2`. 산출물에 영향 없음, 병합 때 브랜치 이름 확인 필요 | - |

## 근거
- smoke(저장소 밖 TEMP): stage1 `--limit 200` → stage2 `--limit 200` rc 0, crop 604행, 넓은 결함 54, test_contract 16 passed. 재실행은 4단계 skipped.
- 전체 출력 대상 pytest 75 passed.
- 현재 코드로 stage2 전체를 저장소 밖에 다시 실행(stage1 입력 복사): crops_cap3/4/6.npz, wide_windows.npz의 모든 배열과 holdout.csv가 `casda002_full/stage2`와 일치.
- 수치: crop 13,606(C1 2,071 / C2 218 / C3 9,993 / C4 1,324), 넓은 결함 1,161(C3 863 / C4 298), val 31/15/175/21, 겹침 0, cap별 weight 합 1. `evidence/20261230_02/CASDA-004-run.md`(브랜치)의 val·val crop·boundary_ok·keep=False 수치와 일치.
- stage1 불변: diff에 stage1 코드 변경 없음, stage1 테스트 통과, 리뷰 전후 전체 출력 파일 sha256 동일. implementer 실행 전후의 stage1 해시 비교는 미확인.
- 노트북: JSON 유효(nbformat 4, 12 cells), magic 줄을 뺀 코드 셀 compile 통과. Colab 실행 미확인.
- 변경 12 files는 tasks T1~T4 파일과 실행 요약뿐. 새 의존성 없음. 항목마다 테스트 commit이 구현 commit보다 앞선다(당시 실패 상태 재실행은 미확인).
