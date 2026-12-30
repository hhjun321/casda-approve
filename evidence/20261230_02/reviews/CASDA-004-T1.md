# CASDA-004-T1 리뷰 (1차)
대상: 45060ca..f4aa1fc (브랜치 CASDA-004/impl2, 확인 시점 09925b3) | 판정: 통과

중간 이상 지적 0건, spec 불일치 없음.

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
| --- | --- | --- | --- | --- |
| 1 | 낮음 | casda/crops.py:81-84 | 후보 없는 넓은 결함의 `dark_center = 1.0`은 contract.md("넓은 결함은 쓰는 후보 중 최소")에 없는 값이다. 전체 실행에서 1건(`917cdbff6.jpg_4_4`, keep=False). 수정 제안: contract.md에 "후보 없으면 1.0" 한 줄 추가 | - |
| 2 | 낮음 | casda/crops.py:96-98 | `overlap_k`는 keep=False crop도 무리에 센다(plan 문구 "이어진 성분 크기"와 일치). 무리에 버려진 crop이 있으면 남은 crop의 가중치가 1/k만큼 작아진다. 참고 사항이며 수정 요구 아님 | - |

## 근거
- pytest(`git archive` 복사본, 저장소 밖): 59 passed, 1 skipped(`CASDA_SMOKE_OUT` 없음). smoke 출력 대상 75 passed, 전체 출력 대상 75 passed.
- 독립 재계산(`casda/crops.py` 미사용, RLE 디코더도 별도 작성). 대상은 중심 결함 13,606 전부, cap 3·4·6.
  - 표본 300개의 bbox·area가 RLE와 일치.
  - wide, z, bucket, 창 크기, x/y 허용 범위, keep, dark_center 불일치 0. 창이 여백 상자를 덮지 못하는 경우 0.
  - 넓은 결함 1,161(C3 863 / C4 298). 후보 x0, dark, boundary_ok 불일치 0. 검은 영역 조건 전 후보 0개 결함 0.
  - overlap_k 불일치 0(3개 cap).
- boundary_ok=False 165 = 경계 조건 대체(후보 있음) C3 144 + C4 20 = 164, 여기에 후보 0개 C4 1. 앞 implementer 참고값 164와의 차이는 이 1건으로 설명된다(164의 계산 방식은 미확인, 추정).
- keep=False(cap4) 329 = 검은 영역 C1 20 / C2 6 / C3 295 / C4 7 + 넓은 결함 C4 1. 일반 328건의 dark_center는 최소 0.10018, 중앙값 0.2087, 최대 0.8096으로 모두 10% 초과이며 plan 2절 규칙과 일치. cap3 372, cap6 288.
- 깨뜨려 확인(복사본, 원복 후 diff 없음). 모두 테스트가 실패했다.

| 깨뜨린 것 | 실패 수 |
| --- | --- |
| bucket을 가까운 비율로 | 4 |
| `MAX_SIDE` 256→255 | 5 |
| `long > MAX_SIDE` → `>=` | 5 |
| h0 이미지 높이 자르기 끄기(C1) | 4 |
| 경계 조건 끄기 | 3 |
| `DARK_MAX` 1.0 | 3 (T3 테스트 포함) |
| `IOU_LINK` 0.3 | 1 |
| class가 달라도 잇기 | 1 |

- 원칙(S6·S9): 결함 bbox·mask를 병합하거나 팽창하는 코드가 없고, crop 행은 중심 결함과 1:1이다.
