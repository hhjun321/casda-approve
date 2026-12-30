# CASDA-004-T3 리뷰 (1차)
대상: 92cabf2..c0a29aa (브랜치 CASDA-004/impl2, 확인 시점 09925b3) | 판정: 통과

중간 이상 지적 0건, spec 불일치 없음.

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
| --- | --- | --- | --- | --- |
| 1 | 낮음 | casda/crop_loader.py:53-56 | `ignore`(다른 class + 8px 띠)는 같은 class 힌트 픽셀과 겹칠 수 있다. plan 2절 문구대로이지만, 다중 class 이미지의 중심 결함 1,522개 중 122개는 결함 일부가 loss 0이 되고 1개는 50% 이상이다(타원 17x17 팽창으로 재계산). CASDA-005의 loss 설계에서 `hint`를 우선할지 확인 필요 | - |
| 2 | 낮음 | casda/crop_loader.py:26-29 | 후보가 없는 넓은 결함(keep=False)을 `load`에 넘기면 빈 배열 `rng.choice`에서 실패한다. train은 weight 0이라 뽑히지 않는다. CASDA-005의 val 순회는 `keep`으로 걸러야 한다 | - |

## 근거
- 실제 이미지 144 crop(cap4, class·다중 class 여부·넓은 결함 여부로 층화, 넓은 결함 48개, keep=True만).
  - `image`/`hint`/`ring`/`ignore` 크기가 모두 bucket과 일치. 창은 이미지 안, 허용 범위(또는 후보) 안. 일반 crop은 중심 bbox 전체를 포함.
  - `hint`가 같은 class mask 밖에 있는 픽셀 0(팽창 없음, 다른 class 없음). 독립 최근접 표본(floor)과의 차이 4픽셀은 결함 픽셀이 `hint`에 빠진 쪽이며 cv2 반올림 차이로 추정.
  - `ring`과 `hint` 겹침 0.
  - 다른 class가 창에 있는 18 crop에서 다른 class 픽셀 중 `ignore`가 아닌 것 0. 유클리드 거리 7px 이내 누락 0, 9px 초과 포함 0(띠 8px).
- 깨뜨려 확인(복사본, 원복). 모두 테스트가 실패했다: 힌트에 다른 class(3), 힌트 팽창(1), ignore 끄기(2), ignore 띠 끄기(2), 넓은 결함 후보 균등 뽑기(1), `DARK_MAX` 1.0(검은 영역 재추첨 테스트 포함).
- `c9a1553`(테스트 입력 좌표 정정)은 구현 commit 앞의 테스트 전용 commit이다.
