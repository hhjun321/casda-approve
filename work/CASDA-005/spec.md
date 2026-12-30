# CASDA-005 2단계 학습 코드와 L4 측정 (spec)

- 작성일: 2026-12-30
- 단계: spec (grilling 완료)
- 근거: `CASDA_개선_SOP.md` 2단계 1·2·3·6·8·9번, CASDA-004 산출물(`$OUT/stage2/`, `casda/crop_loader.py`), CASDA-004 spec S3(원본 `scripts/train_controlnet.py`를 복사해 고친다)

## 결정
- T1 힌트와 loss 0 겹침: 힌트(같은 class mask)가 우선한다. 겹치는 곳은 "결함 안"(가중치 1). loss 0은 다른 class 결함 자체와 힌트 밖의 그 띠에만 (사용자, 2026-12-30; CASDA-004 리뷰 지적 122건).
- T2 배치: bucket을 그 bucket crop 가중치 합에 비례해 고른 뒤, bucket 안에서 가중치로 배치 크기만큼 뽑는다. 한 배치는 같은 bucket.
- T3 class별 상한: 설정 dict(기본 `{1: 4, 2: 4, 3: 4, 4: 4}`). class마다 해당 `crops_cap{n}.npz` 행을 골라 합친다. 값은 CASDA-006.
- T4 검증·조기 종료: 고정 seed(noise, timestep)로 검증 loss를 영역별(안/띠/바깥)로 기록. 평가 주기와 인내 횟수 N은 설정값(CASDA-006에서 정함). 생성 샘플 몇 장을 함께 저장.
- 사실(investigator, 원본 `D:\project\CASDA\CASDA\scripts\train_controlnet.py`): SD1.5 + `lllyasviel/sd-controlnet-canny`, ControlNet만 학습. 512 정사각 고정·bucket 없음, 힌트는 mask·edge·texture 3채널 합성, 검증 split·검증 loss 없음, 일반 AdamW만, 좌우 뒤집기만. resume 버그 2건(optimizer 생성 뒤 ControlNet 객체 교체 → 불러온 가중치 미갱신, accumulation>1이면 재시작 스텝 어긋남). 이 PC는 GPU 없음, torch 깨짐(`No module named 'torchgen'`), diffusers 없음.
- T5 학습 코드: 원본을 복사하지 않고 새로 짠다(`casda/train.py`, `scripts/train_controlnet.py`). 원본에서는 Min-SNR 계산, 모델 불러오기, checkpoint 삭제 로직만 옮긴다. S3을 대체한다.
- T6 기반 모델: `stable-diffusion-v1-5/stable-diffusion-v1-5`(runwayml 저장소 내려감, 공식 미러), ControlNet 시작 `lllyasviel/sd-controlnet-canny`. 둘 다 설정값. 받아지는지는 Colab 첫 실행에서 확인.
- T7 의존성: `requirements-train.txt`(torch, diffusers, transformers, bitsandbytes, safetensors, Colab L4 버전 고정). `requirements.txt`는 그대로.
- T8 정밀도·resume: 고정 모델 bf16, ControlNet fp32 가중치 + bf16 autocast, bf16에서 GradScaler 없음. checkpoint = ControlNet, optimizer, lr scheduler, step, 난수 상태(torch·numpy·샘플러), 최고 검증 loss, 조기 종료 카운트. 최근 3개 + 최고 검증 1개. resume 왕복 테스트(같은 다음 배치·같은 가중치).
- T9 테스트: 로컬은 numpy 부분(샘플러, prompt, 뒤집기 일치, max-pool), Colab L4는 torch 부분(영역 loss, resume 왕복, 짧은 학습 smoke)을 노트북 출력으로 evidence에. Colab 실행은 사용자가 한다.
- T10 bucket별 배치 크기: 512×512 bucket 배치 B 기준으로 면적에 반비례(384 bucket ≈ 1.33B, 256 bucket 2B, 128 bucket 4B). bucket 고르는 확률은 (bucket crop 가중치 합 ÷ 그 bucket 배치 크기)에 비례해 crop 노출이 CASDA-004 가중치와 맞게 한다. B는 L4 측정으로 정한다.
- T11 L4 측정(`scripts/measure_l4.py`): bucket 7종 × B 후보 {1, 2, 4, 8}로 실제 학습 스텝 20회(워밍업 5회 제외) → 스텝 시간 중앙값, 최대 GPU 메모리를 `l4_measure.json`에. 메모리가 L4 한도의 85% 이하인 가장 큰 B를 추천값으로. 스텝 상한은 측정값과 Colab 세션 시간으로 계산하는 식만 남기고 값은 CASDA-006.

## 작은 작업 합치기
적용하지 않음.
