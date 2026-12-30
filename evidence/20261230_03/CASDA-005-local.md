# CASDA-005 T1~T3 로컬 확인 (회차 20261230_03)

- 환경: Windows, Python 3.13.14, GPU 없음, `import torch` 실패(`No module named 'torchgen'`), diffusers 없음.
- pytest: 70 passed, 2 skipped (`tests/test_contract.py`: `CASDA_SMOKE_OUT 없음`, `tests/test_train_torch.py`: torch import 실패). 변경 전 기준 59 passed, 1 skipped.
- `python -m py_compile casda/*.py scripts/*.py tests/*.py`: 통과.
- `scripts/train_controlnet.py --help`, `scripts/measure_l4.py --help`: rc 0 (torch는 `--help` 뒤에 import).
- `notebooks/03_train.ipynb`: JSON 작성 후 코드 셀(`%`, `!` 줄 제외) `ast.parse` 통과. 실행은 안 함.

## T1 전체 데이터 (`tools/validation/out/casda002_full`, cap 전부 4, seed 42)

- 조합 행 수 13606, 학습 가중치 > 0인 행 12610, 검증(val·keep) 667.
- 샘플러 2만 배치 뽑기, class별 노출 비율:

| class | 가중치 몫 | 노출 B=1 | 노출 B=8 |
| --- | --- | --- | --- |
| 1 | 23.19% | 23.36% | 22.95% |
| 2 | 7.36% | 7.46% | 7.45% |
| 3 | 51.04% | 50.80% | 51.40% |
| 4 | 18.41% | 18.38% | 18.19% |

- bucket 확률(B=1): {0: 0.2708, 1: 0.0715, 2: 0.312, 3: 0.1814, 4: 0.0001, 5: 0.0473, 6: 0.1169}
- 실제 이미지 조립(bucket마다 4개 + 넓은 결함 8개, thread 4)과 검증 crop 일부 조립: 36개 정상.

## 깨뜨려 확인 (T1, 각각 해당 테스트 1건 실패 확인 후 원복)

| 깨뜨린 것 | 실패한 테스트 |
| --- | --- |
| bucket 확률에서 ÷B_b 제거 | `test_sampler_exposure_follows_weight` |
| 뒤집기를 이미지에만 | `test_flip_moves_image_and_masks_together` |
| 영역 우선순위 hint<ignore | `test_region_map_priority` |
| z 집합을 {2,4,6}으로 | `test_prompt_and_zoom_rounding` |
| 샘플러 상태 복원 끄기 | `test_sampler_state_restores_next_batch` |

## torch 없이 확인 못 한 것 (T4 Colab에서 확인)

- `casda/train.py` 전체(실행 0회)와 `tests/test_train_torch.py`(작성만, 실행 0회).
- 모델 내려받기(`base_model`, `controlnet_init`), bf16 autocast forward/backward, gradient checkpointing.
- `AdamW8bit` 상태 저장·불러오기, 생성 샘플, resume 일치.
- `measure_l4.py`의 측정 루프(요약 계산 `summarize`만 로컬 테스트).
- `requirements-train.txt`의 고정 버전: PyPI에 있는 버전인 것만 확인. Colab L4 이미지(사전 설치 torchvision 등)와의 호환은 확인 안 함.

## plan에 없어 정한 것

- DataLoader 대신 배치 안 thread 병렬(`num_workers`), prefetch 없음: 샘플러 상태가 소비한 배치와 항상 일치. crop 위치·뒤집기는 샘플러가 배치와 함께 뽑은 seed로 정함.
- checkpoint는 검증 때(`eval_every`)와 마지막 스텝에 저장.
- CKPT에 `step_*`가 있는데 `--resume`이 없으면 중단(기존 checkpoint 보호). `--resume latest`인데 없으면 처음부터.
- loss가 유한하지 않으면 중단.
- 조기 종료의 검증 loss는 학습과 같은 식(Min-SNR 가중), `loss_in/band/out`은 가중 전 영역별 MSE. 검증은 VAE latent의 mode.
- 생성 샘플: DDIM 30스텝, CFG 없음.
- `l4_measure.json`의 `bucket`은 crop 메타데이터의 번호(0~6), 메모리 GB는 2^30.
- z가 두 값의 가운데(2.5, 3.5, 5)면 작은 값.
