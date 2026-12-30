# CASDA-005 tasks

- 근거: `plan.md`, `contract.md` (plan 승인 2026-12-30T11:08:56+0900)
- 실행: **implementer 하나, worktree 하나**(브랜치 `CASDA-005/impl`, master에서 분기)에서 T1~T3 순서대로. 항목마다 테스트 commit 먼저, 구현 commit 다음.
- T4는 사용자가 Colab L4에서 실행한다. 그 출력이 evidence에 들어온 뒤 reviewer 하나가 `evidence/<회차>/reviews/CASDA-005-T{n}.md`에 항목별 판정.
- main 병합은 사용자.

| 항목 | 내용 | 파일 | 완료 기준 |
| --- | --- | --- | --- |
| T1 | 학습 데이터 조립(numpy) | `casda/train_data.py`, `tests/test_train_data.py` | plan 3절 로컬 테스트 통과. 깨뜨려 확인: bucket 확률에서 ÷B_b 빼기, 뒤집기를 이미지에만, 영역 우선순위 hint<ignore, z 반올림 집합 바꾸기, 샘플러 상태 복원 끄기. 전체 로컬 stage2 출력(`D:/project/CASDA_APPROVE/tools/validation/out/casda002_full`)으로 cap 전부 4 조합 행 수 13,606, 샘플러 2만 배치 뽑기에서 class별 노출 비율이 가중치 몫과 ±2%p |
| T2 | 학습 코드(torch) | `casda/train.py`, `configs/train_default.json`, `requirements-train.txt`, `tests/test_train_torch.py` | 로컬: `python -m py_compile` 통과, torch 테스트는 skip으로 표시되고 다른 테스트 영향 없음. 코드가 plan 2절(bf16·GradScaler 없음, AdamW8bit, 객체 생성 뒤 상태 불러오기, 최근 3개+best, log.jsonl)을 따름 |
| T3 | 진입점·측정·노트북 | `scripts/train_controlnet.py`, `scripts/measure_l4.py`, `notebooks/03_train.ipynb` | `py_compile` 통과, `--help` 동작(torch 없이 import 실패하면 그 사실을 evidence에 적고 py_compile로 대체), 노트북 JSON 유효, 셀 순서가 plan 2절과 같음. 요약 `evidence/<회차>/CASDA-005-local.md` |
| T4 | Colab L4 실행(사용자) | `evidence/<회차>/CASDA-005-colab.md`(노트북 출력 요약), `l4_measure.json` 사본 | torch 테스트 통과, smoke 30스텝 loss 유한·검증 loss 기록, resume 뒤 재시작 스텝과 다음 배치 일치, `l4_measure.json` 생성(bucket 7종 × B 4종, OOM 표시 포함) |

## 공통
- 외부 데이터 읽기만. 새 의존성은 `requirements-train.txt`(torch, diffusers, transformers, bitsandbytes, safetensors)에만.
- `requirements.txt`, stage1·stage2 코드 동작 불변(기존 테스트 통과).
