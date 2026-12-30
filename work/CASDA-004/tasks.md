# CASDA-004 tasks

- 근거: `plan.md`, `contract.md` (plan 승인 2026-12-30T09:43:16+0900)
- 실행: **implementer 하나, worktree 하나**(브랜치 `CASDA-004/impl`, master에서 분기)에서 순서대로. 항목마다 테스트 commit 먼저, 구현 commit 다음.
- 리뷰: 모든 항목이 끝나면 reviewer 하나가 `evidence/<회차>/reviews/CASDA-004-T{n}.md`에 항목별 판정.
- main 병합은 사용자.

| 항목 | 내용 | 파일 | 완료 기준 |
| --- | --- | --- | --- |
| T1 | crop 기하, 넓은 결함 창 후보, 겹침 무리 | `casda/crops.py`, `tests/test_crops.py` | plan 4절 crops 테스트 통과. 깨뜨려 확인: bucket을 가까운 비율로(덮지 못함 검출), L 경계 256→255, 경계 조건 끄기, IoU 0.5→0.3 |
| T2 | 검증 분리, 샘플링 가중치 | `casda/holdout.py`, `casda/sampling.py`, `tests/test_holdout.py`, `tests/test_sampling.py` | plan 4절 테스트 통과. 깨뜨려 확인: 최소 15장 끄기, √ 대신 원래 비율, 1/k 끄기 |
| T3 | crop 잘라내기 | `casda/crop_loader.py`, `tests/test_crop_loader.py` | plan 4절 테스트 통과. 깨뜨려 확인: 힌트에 다른 class 넣기, mask 팽창, loss 0 영역 끄기 |
| T4 | 진입점·노트북·계약·실행 | `scripts/stage2_prepare.py`, `notebooks/02_stage2.ipynb`, `tests/test_contract.py` | `--limit 200` smoke(stage1 smoke 출력 위)가 끝나고 `test_contract.py` 통과. 전체 로컬 실행(OUT=`D:/project/CASDA_APPROVE/tools/validation/out/casda002_full`)에서 crop 행 13,606(C1 2,071 / C2 218 / C3 9,993 / C4 1,324), 넓은 결함 1,161개(C3 863 / C4 298, `corrections.md` C1), class별 val ≥ 15장, train/val 이미지 겹침 0, cap별 weight 합 1. summary 수치를 evidence 요약에 기록. 기존 stage1 동작·테스트 불변. 노트북 JSON 유효 |

## 공통
- 외부 데이터는 읽기만: `D:\project\severstal-steel-defect-detection`, `D:\project\severstal_project\splits`.
- smoke 출력은 저장소 밖 임시 폴더, 전체 실행은 위 git 제외 경로. 요약만 `evidence/<회차>/`.
- 새 의존성 없음.
