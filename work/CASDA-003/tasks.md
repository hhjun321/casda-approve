# CASDA-003 tasks

- 근거: `plan.md`, `contract.md` (plan 승인 2026-12-30T08:53:00+0900)
- 실행: 항목이 순서대로 의존하므로 **implementer 하나, worktree 하나**(브랜치 `CASDA-003/impl`, master에서 분기)에서 순서대로 한다. 항목마다 테스트 commit을 먼저 하고 구현 commit을 한다.
- 리뷰: 모든 항목이 끝나면 reviewer 하나가 항목별 판정을 `evidence/<회차>/reviews/CASDA-003-T{n}.md`에 남긴다.
- main 병합은 사용자.

| 항목 | 내용 | 파일 | 완료 기준 |
| --- | --- | --- | --- |
| T1 | 결함별 셀, bg 그룹 확정 | `casda/hierarchy.py`(defect_cells, final_groups), `tests/test_hierarchy.py` | plan 4절 footprint/ring·그룹 합치기 테스트 통과. 깨뜨려 확인: ring 8-이웃→4-이웃, 합치기 기준 30→29, 중심 거리→무작위 |
| T2 | subtype, leaf | `casda/hierarchy.py`(subtypes, leaves), `tests/test_hierarchy.py` | plan 4절 subtype·leaf 테스트 통과. 깨뜨려 확인: 판정 순서(aspect 먼저), leaf 기준 20, `low` 결함 -1 |
| T3 | 진입점·노트북·계약·실행 | `scripts/stage1_prepare.py`, `notebooks/01_stage1.ipynb`, `tests/test_contract.py` | `--limit 200` smoke가 `hierarchy`까지 끝나고 `test_contract.py`가 새 산출물 5개를 통과. 전체 로컬 `--only hierarchy`(OUT=`D:/project/CASDA_APPROVE/tools/validation/out/casda002_full`)에서 subtype 기준값이 C1 2.89/0.871, C2 10.39/0.860, C3 4.63/0.837, C4 2.30/0.827(±0.01), `expected_check.subtype_cuts.match=true`. class별 남은 그룹 수·leaf 수를 evidence 요약에 기록. 기존 단계 동작 불변(기존 테스트 통과). 노트북 JSON 유효 |

## 공통
- 외부 데이터는 읽기만 한다: `D:\project\severstal-steel-defect-detection`, `D:\project\severstal_project\splits`.
- smoke 출력은 저장소 밖 임시 폴더. 전체 실행은 위 git 제외 경로. 요약만 `evidence/<회차>/`.
- 새 의존성 없음.
