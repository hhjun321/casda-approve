# CASDA-005 계약 — 학습 설정, checkpoint, 로그, L4 측정

## configs/train_default.json (키)
| 키 | 형 | 기본 | 뜻 |
| --- | --- | --- | --- |
| cap | {"1".."4": 3|4|6} | 전부 4 | class별 확대 배율 상한 |
| B | int | 1 | 512×512 bucket 배치 |
| lr, weight_decay, warmup | float, float, int | 1e-5, 1e-2, 0 | optimizer·scheduler |
| loss_ratio | [안, 띠, 바깥] | [1, 0.5, 0.1] | 영역 비율 |
| snr_gamma | float | 5 | Min-SNR |
| eval_every, patience, max_steps | int | 500, 5, 20000 | 검증·조기 종료(CASDA-006에서 정함) |
| seed | int | 42 | |
| base_model, controlnet_init | str | 위 plan | HF id |
| num_workers | int | 4 | |

## $CKPT/
- `step_{n}/`: `controlnet/`(diffusers save_pretrained, safetensors), `state.pt`(optimizer, lr_scheduler, step, torch·cuda RNG, sampler bit_generator state, best_val, bad_evals). 최근 3개.
- `best/`: 최고 검증 시점의 `controlnet/`와 `state.pt`.
- `log.jsonl`: 한 줄 = `{"step", "kind": "train"|"val", "loss", "loss_in", "loss_band", "loss_out", "lr", "sec"}`.
- `samples/step_{n}.png`: 검증 crop 앞 4개 생성(고정 seed) + 힌트.

## l4_measure.json
`{"gpu", "total_mem_gb", "runs": [{"bucket", "B", "batch", "step_sec_median", "max_mem_gb", "oom"}], "recommended_B", "max_steps_formula", "session_sec", "max_steps"}`
