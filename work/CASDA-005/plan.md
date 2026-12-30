# CASDA-005 plan — 2단계 학습 코드와 L4 측정

- 근거: `work/CASDA-005/spec.md`(승인 2026-12-30T11:04:57+0900), `CASDA_개선_SOP.md` 2단계 1·2·3·6·8·9번
- 계약: `work/CASDA-005/contract.md`
- 입력: `$OUT/stage1/`(`defects.csv`, `steel_mask.csv`), `$OUT/stage2/`(`crops_cap{3,4,6}.npz`, `wide_windows.npz`), 원본 이미지, `casda/crop_loader.py`

## 1. 파일 구성

```
casda/train_data.py         # numpy만: 학습 crop 조합(class별 cap), 샘플러, 배치 조립(뒤집기, prompt), 영역 가중치 맵, 검증 세트
casda/train.py              # torch: 모델 불러오기, loss, 학습 스텝, 검증, checkpoint, 학습 루프
scripts/train_controlnet.py # 진입점: 설정 JSON + 환경변수(DATA, OUT, CKPT)
scripts/measure_l4.py       # L4 측정(T11)
configs/train_default.json  # 기본 설정
notebooks/03_train.ipynb    # Colab: requirements-train 설치 → torch 테스트 → smoke 학습 → resume 확인 → L4 측정
requirements-train.txt      # T7
tests/test_train_data.py    # 로컬(numpy)
tests/test_train_torch.py   # torch 테스트. torch import가 안 되면 모듈 전체 skip(로컬), Colab에서 실행
```

## 2. 동작

### train_data.py (numpy, 로컬 테스트)
- **crop 조합(T3)**: 설정 `cap = {class: 3|4|6}`. class c 행은 `crops_cap{cap[c]}.npz`에서 가져와 하나의 표로 합친다. 가중치는 합친 표에서 `casda/sampling.weights`로 다시 계산한다(class 몫 √n, class 안 1/k; 겹침 k는 각 cap 파일 값). train·keep 행만 학습, val·keep 행은 검증.
- **배치 크기(T10)**: 512×512 bucket 배치 `B`(설정). bucket b의 배치 `B_b = max(1, round(B × 512² / (w_b × h_b)))`.
- **샘플러(T2, T10)**: bucket 확률 ∝ `W_b / B_b`(W_b = bucket의 학습 가중치 합). bucket 안에서는 가중치 비례로 `B_b`개를 복원 추출. 상태는 `numpy.random.Generator` 하나(checkpoint에 bit_generator state 저장).
- **배치 조립**: crop마다 `crop_loader.load` → 좌우·상하 뒤집기 각 50%(이미지·hint·ring·ignore 같이). 이미지별 원본·강판 mask·결함은 프로세스 안 LRU 캐시.
- **prompt(spec CASDA-004 S8, SOP 2단계 2번)**: `"{subtype}, steel defect class {c}, on bg_g{g} surface, zoom {z}x"`. subtype 이름은 leaf 대표 subtype(0 linear_scratch, 1 irregular, 2 compact_blob), z는 {2, 3, 4, 6} 중 가장 가까운 값.
- **영역 가중치 맵(T1, SOP 6번)**: hint·ring·ignore를 8배 max-pool로 latent 크기로 줄인 뒤, 칸마다 우선순위 hint > ignore > ring > 바깥으로 영역 번호(0 안, 1 띠, 2 바깥, 3 무시)를 정한다. hint가 우선하므로 힌트 결함과 겹친 다른 class 띠는 "안"이 된다.
- **검증 세트(T4)**: val·keep crop 전부. crop마다 위치는 허용 범위 가운데(넓은 결함은 검은 영역이 가장 적은 후보), 뒤집기 없음, noise seed와 timestep은 crop 순번으로 고정.

### train.py (torch)
- **모델(T6)**: 설정 `base_model`(기본 `stable-diffusion-v1-5/stable-diffusion-v1-5`), `controlnet_init`(기본 `lllyasviel/sd-controlnet-canny`). VAE·UNet·텍스트 인코더는 bf16, `requires_grad=False`. ControlNet은 fp32 가중치, gradient checkpointing.
- **입력**: target = 회색조 이미지를 3채널로 복제, [-1, 1]. 힌트 = hint mask 3채널 복제, [0, 1](SOP W1: mask만).
- **loss(SOP 6번)**: 노이즈 예측 MSE(채널 평균, latent 칸별) → 영역별 평균(안, 띠, 바깥; 무시 칸 제외) → `(1·안 + 0.5·띠 + 0.1·바깥) / (있는 영역의 가중치 합)` → Min-SNR(γ=5, 원본 `_compute_snr` 옮김) 표본 가중 → 배치 평균. 비율은 설정값.
- **정밀도(T8)**: `torch.autocast("cuda", dtype=torch.bfloat16)`, GradScaler 없음. optimizer `bitsandbytes.optim.AdamW8bit`(설정 lr 1e-5, weight decay 1e-2, cosine, warmup 설정값).
- **학습 루프**: 스텝마다 샘플러 배치 → forward/backward → step. `eval_every` 스텝마다 검증 loss(영역별 기록) + 생성 샘플(검증 crop 앞 4개, 고정 seed) 저장. 검증 loss가 `patience`회 연속 나아지지 않거나 `max_steps`에 닿으면 멈춤. 값은 설정(CASDA-006에서 정함).
- **checkpoint(T8)**: `$CKPT/step_{n}/`에 ControlNet(safetensors), optimizer, lr scheduler, step, 난수 상태(torch CPU·CUDA, numpy 샘플러), 최고 검증 loss, 조기 종료 카운트. 최근 3개 유지, 최고 검증은 `$CKPT/best/`. `--resume latest`는 모델·optimizer를 만든 **뒤 그 객체에** 상태를 불러온다(원본 버그 회피). accumulation은 쓰지 않으므로 재시작 스텝은 저장된 step 그대로.
- **로그**: `$CKPT/log.jsonl`(스텝, 학습 loss 영역별, lr, 스텝 시간, 검증 결과).

### scripts/measure_l4.py (T11)
- bucket 7종 × `B` 후보 {1, 2, 4, 8}(bucket 배치는 T10 식). 조합마다 실제 학습 스텝 20회, 앞 5회 제외 스텝 시간 중앙값, `torch.cuda.max_memory_allocated` 최대. OOM이면 그 조합은 `oom: true`로 기록하고 다음으로.
- `l4_measure.json`: 조합별 결과, GPU 이름·총 메모리, 메모리 85% 이하에서 가장 큰 B(추천), 스텝 상한 식 `max_steps = floor(세션 초 × 0.8 / 가중 평균 스텝 시간)`(가중 = bucket 확률). 세션 초는 인자.

### configs/train_default.json
cap, B, lr, weight_decay, warmup, loss 비율, snr_gamma, eval_every, patience, max_steps, seed, base_model, controlnet_init, num_workers. 기본: cap 전부 4, B 1, 비율 1/0.5/0.1, snr_gamma 5, seed 42. 나머지는 CASDA-006.

### notebooks/03_train.ipynb
Drive 마운트 → 저장소 → `pip install -r requirements-train.txt` → 이미지 `/content/tmp` 복사(01과 같은 방식) → `pytest tests/test_train_torch.py` → smoke 학습(`max_steps 30`, `eval_every 10`) → 같은 CKPT로 `--resume latest`해서 5스텝 더(재시작 스텝·다음 배치 일치 확인 출력) → `measure_l4.py` → 결과 출력 셀.

## 3. 테스트
- 로컬 `test_train_data.py`: 샘플러 노출이 가중치에 비례(큰 표본 통계, 허용 오차), bucket 배치 크기 식, 뒤집기에서 이미지·mask 일치, prompt 형식과 z 반올림, 영역 맵 우선순위(힌트∩다른 class 띠 → 안, 띠∩무시 → 무시), class별 cap 조합 행 수, 검증 세트 고정성(두 번 만들면 같음), 샘플러 상태 저장·복원 뒤 같은 다음 배치.
- torch `test_train_torch.py`(로컬은 skip): 영역 loss가 손 계산과 같음, Min-SNR 값, 무시 칸이 gradient에 기여하지 않음, 작은 nn.Module로 checkpoint 저장→불러오기 뒤 같은 가중치·optimizer 상태·다음 배치.
- Colab 실행은 사용자: 노트북 출력(torch 테스트 결과, smoke loss 곡선 유한, resume 일치, `l4_measure.json`)을 `evidence/<회차>/`에 저장한 뒤 리뷰한다.

## 4. 범위 밖
- 파라미터 비교·본 학습·class별 cap 선택·스텝 상한 값(CASDA-006).
- 3단계 생성.
