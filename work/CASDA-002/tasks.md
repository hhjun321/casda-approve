# CASDA-002 tasks

- 근거: `plan.md`, `contract.md` (plan 승인 2026-12-29T15:25:42+0900)
- 실행: 항목이 순서대로 서로 의존하므로 **implementer 하나, worktree 하나**(브랜치 `CASDA-002/impl`)에서 순서대로 한다. 항목마다 테스트 commit을 먼저 하고 구현 commit을 한다.
- 리뷰: 모든 항목이 끝나면 reviewer 하나가 항목별 판정을 `evidence/<회차>/reviews/CASDA-002-T{n}.md`에 남긴다.
- main 병합은 사용자.

| 항목 | 내용 | 파일 | 완료 기준 |
| --- | --- | --- | --- |
| T1 | 경로·RLE·결함 추출 | `casda/__init__.py`, `casda/paths.py`, `casda/rle.py`, `casda/defects.py`, `tests/test_rle.py`, `tests/test_defects.py`, `requirements.txt` | RLE 왕복, 8-연결, 꼬리 테스트 통과. 로컬 전체 데이터에서 `tail != low` 13,606개, class별 하한 C1 171.1 / C2 413.1 / C3 97.1 / C4 141.6px(±0.1), 표준편차는 표본 표준편차(ddof=1). 정정: `corrections.md` C1 |
| T2 | 강판 mask·셀 특징 | `casda/steel_mask.py`, `casda/cells.py`, `tests/test_steel_mask.py`, `tests/test_cells.py` | 검은 영역 테스트 통과. AROMA `_extract_context_features` 복사본과 같은 입력에서 값 일치(상대오차 1e-6). 셀 shape (100,5), 키 0..242 |
| T3 | 빈 경우 분포·bg 그룹 후보 | `casda/empty_dist.py`, `casda/groups.py`, `tests/test_empty_dist.py`, `tests/test_groups.py` | 합성 데이터에서 실제 결함이 빈 경우보다 지표가 크다. K별 라벨 길이 = 이미지 수, 샘플 그림 파일 생성 |
| T4 | 진입점·노트북·smoke | `scripts/stage1_prepare.py`, `notebooks/01_stage1.ipynb`, `tests/test_contract.py` | `--limit 200` smoke가 모든 단계를 끝내고 산출물이 `contract.md`를 만족(`test_contract.py`가 smoke 출력 검사). 산출물 있으면 건너뛰기, `--force` 재생성 동작. 노트북 JSON 유효 |

## 공통
- 외부 데이터는 읽기만 한다: `D:\project\severstal-steel-defect-detection`, `D:\project\severstal_project\splits`, `D:\project\aroma`(AROMA 함수 원문 참조).
- smoke·전체 실행 출력은 저장소 밖 임시 폴더 또는 `tools/validation/out/`처럼 git 제외 경로에 둔다. 요약만 `evidence/<회차>/`에 남긴다.
- 새 의존성은 `requirements.txt`의 numpy, pandas, opencv-python-headless, scikit-image, scikit-learn, pytest 범위 안에서만.
