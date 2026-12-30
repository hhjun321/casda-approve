# CASDA-005 2단계 학습 코드와 L4 측정 (spec)

- 작성일: 2026-12-30
- 단계: spec (결정 진행 중)
- 근거: `CASDA_개선_SOP.md` 2단계 1·2·3·6·8·9번, CASDA-004 산출물(`$OUT/stage2/`, `casda/crop_loader.py`), CASDA-004 spec S3(원본 `scripts/train_controlnet.py`를 복사해 고친다)

## 결정
- T1 힌트와 loss 0 겹침: 힌트(같은 class mask)가 우선한다. 겹치는 곳은 "결함 안"(가중치 1). loss 0은 다른 class 결함 자체와 힌트 밖의 그 띠에만 (사용자, 2026-12-30; CASDA-004 리뷰 지적 122건).
- T2 배치: bucket을 그 bucket crop 가중치 합에 비례해 고른 뒤, bucket 안에서 가중치로 배치 크기만큼 뽑는다. 한 배치는 같은 bucket.
- T3 class별 상한: 설정 dict(기본 `{1: 4, 2: 4, 3: 4, 4: 4}`). class마다 해당 `crops_cap{n}.npz` 행을 골라 합친다. 값은 CASDA-006.
- T4 검증·조기 종료: 고정 seed(noise, timestep)로 검증 loss를 영역별(안/띠/바깥)로 기록. 평가 주기와 인내 횟수 N은 설정값(CASDA-006에서 정함). 생성 샘플 몇 장을 함께 저장.
