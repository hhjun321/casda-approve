# CASDA-002 1단계 구현: 결함 추출과 배경 사전 계산 (spec)

- 작성일: 2026-12-29
- 단계: spec (grilling 완료, 승인 대기)
- 근거: `CASDA_개선_SOP.md` 3장 1단계
- 목적: SOP 1단계를 `casda-approve` 코드로 구현해 Colab L4 + Drive에서 돌린다.

## 사실 확인
- 저장소에 commit이 없다(`master`, 빈 이력). implementer는 worktree에서 일하므로 기준 commit이 필요하다.
- 셀 특징: AROMA `scripts/distribution_profiling.py:213` `_extract_context_features`가 정본 구현이다. texture_entropy는 LBP 히스토그램 엔트로피, orientation_consistency는 기울기 방향 엔트로피로 계산한다. 약식 검증(`tools/validation/common.py`)은 이름만 같고 계산식이 다르다.
- 약식 검증 코드(`tools/validation/`)에 RLE 디코드, 연결성분, 강판 mask, 셀 그리드, subtype 판정 로직이 이미 있다.

## 결정
- Q1 범위: CASDA-002는 SOP 1단계 1~5·9~10번 + bg 그룹 K 후보(8/10/12) 샘플 그림까지. bg 그룹 확정·subtype·계층 표·leaf 병합은 CASDA-003(사용자가 K와 이름을 정한 뒤).
- Q2 셀 특징: AROMA `_extract_context_features`를 그대로 옮긴다. 3단계 구간 기준값은 clean 셀 3분위(G2-c).
- Q3 구조: 패키지 `casda/` (`rle.py`, `defects.py`, `steel_mask.py`, `cells.py`, `empty_dist.py`, `paths.py`), 진입점 `scripts/stage1_prepare.py`, 노트북 `notebooks/01_stage1.ipynb`(AROMA 방식: Drive 마운트, `/content/tmp` 복사, 끝난 단계 건너뛰기, 출력 확인 셀). 경로는 환경변수 `DATA`, `SPLIT`, `OUT`. `tools/validation/`은 참고만.
- Q4 산출물(`$OUT/stage1/`): `defects.csv`(id, 이미지, class, bbox, 면적, RLE, 꼬리 표시, aspect, solidity), `steel_mask.csv`(이미지별 검은 영역 RLE), `cells.npz`(이미지×100셀×5특징, 셀별 검은 비율, 결함 겹침), `cell_edges.json`, `empty_dist.npz`(class별 빈 경우 분포), `groups_preview/K{8,10,12}.png`. 이미지 파일은 저장하지 않는다.
- Q5 테스트: pytest 단위 테스트(합성 mask: RLE 왕복, 8-연결 분리, 꼬리 기준, 강판 mask, 셀 그리드 shape) + 로컬 200장 smoke 실행(`evidence/<회차>/`).
- Q6 첫 commit: 하네스·문서·`tools/validation`·`work/` 포함, push 없음.
