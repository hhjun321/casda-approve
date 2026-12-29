# CASDA-002-T2 리뷰 (1차)
대상: `master...CASDA-002/impl` (끝 commit 296d1d0) | 판정: 통과

| # | 심각도 | 위치 | 내용 | 깨뜨려 확인 |
| --- | --- | --- | --- | --- |
| 1 | 낮음 | `tests/test_steel_mask.py:16-19` | `test_small_dark_spot_is_opened_away`가 opening을 검증하지 않는다. 12x12 점은 blur 뒤 밝기가 20 아래로 내려가지 않아 opening 전에도 0px이다. 수정 제안: 점을 18x18이나 20x20으로 (opening 전 52px / 88px, 후 0px) | `MORPH_OPEN` 제거 → 23 passed (못 잡음) |
| 2 | 낮음 | `tests/test_cells.py:9-10` | "원문 복사"라고 적었지만 시그니처의 type annotation이 빠졌다. 함수 본문 AST는 AROMA 원본과 같아 대조 효력에는 영향 없다 | 해당 없음 |
| 3 | 낮음 (추정) | `casda/cells.py:87` | `steel` 단계에서 부모 프로세스가 OpenCV를 쓴 뒤 `Pool`을 fork한다. Linux(Colab)에서 멈추는 사례가 알려진 조합이다. Colab 실행은 확인하지 않았다. 첫 실행에서 `cells`가 멈추면 `--only cells`로 분리해 본다 | 미확인 |

## 근거
- AROMA `scripts/distribution_profiling.py`의 `_extract_context_features`와 `casda/cells.py`의 함수는 AST가 완전히 같다. AROMA도 `cv2.IMREAD_GRAYSCALE`로 읽고 64px 격자를 쓴다(366, 385행 부근).
- `test_features_match_aroma`: 100셀 전부 상대오차 1e-6. shape (100,5) float32.
- `--limit 200` smoke: steel 400장, cells 40,000셀. `test_contract.py`가 keys 0..242와 `cell_edges.json` 재계산 일치를 통과.
- 테스트 commit e4c066e → 구현 a1e21f0.
- 전체 데이터의 steel·cells 단계는 실행하지 않았다(plan상 Colab).

## 깨뜨려 확인
| 바꾼 것 | 결과 |
| --- | --- |
| LBP 히스토그램 bin 10 → 11 | `test_features_match_aroma` 실패 |
| Sobel ksize 3 → 5 | `test_features_match_aroma` 실패 |
| FFT 반경 `//4` → `//3` | `test_features_match_aroma` 실패 |
| 특징 순서 뒤집기 | `test_features_match_aroma` 실패 |
| 3분위 셀 선택 `<` → `<=` | `test_edges_use_non_dark_cells` 실패 |
| opening 제거 | 통과함 (지적 1) |

## spec 불일치
없음.
