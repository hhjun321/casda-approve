# CASDA-002 smoke 요약 (20261229_01)

## 결론
- T1 전체 데이터 완료 기준 충족 (정정 `corrections.md` C1 반영): `tail != low` 13,606개, class별 하한 ±0.1px 일치, `match=true`.
- `--limit 200` 전 단계 완료, `pytest` 29/29 통과 (contract 검사 6개 포함, `CASDA_SMOKE_OUT` 지정).

## smoke (`--limit 200`, 저장소 밖 임시 OUT)
| 단계 | 입력 | 출력 | 시간(초) |
| --- | --- | --- | --- |
| defects | 200 | 614 | 12.3 |
| steel | 400 | 400 | 6.1 |
| cells | 400 | 40000 | 43.6 |
| empty | 614 | 460 | 24.4 |
| groups | 400 | 30 | 6.0 |

- 기대값 대조: 대상 아님(match=null). low 제외 604개 {'1': 106, '2': 11, '3': 444, '4': 43}
- 확인: 재실행 시 전 단계 건너뜀, `--force --only groups` 재생성, `--limit` 산출물이 있는 OUT에 전체 실행 시 중단.

## 전체 데이터 `defects` 단계 (236.6초, 결함 13,876개)
| class | 기대 수 | 실측 수 | 기대 하한 | 실측 하한 |
| --- | --- | --- | --- | --- |
| C1 | 2,071 | 2,071 | 171.1 | 171.075 |
| C2 | 218 | 218 | 413.1 | 413.143 |
| C3 | 9,993 | 9,993 | 97.1 | 97.138 |
| C4 | 1,324 | 1,324 | 141.6 | 141.619 |

- 기준: 표본 표준편차(ddof=1), 실수 하한 비교(`면적 < 10^(μ−2.5σ)`, 반올림 없음).

## 깨뜨려 확인한 검사 (모두 테스트 실패 후 원복)
| 바꾼 것 | 실패한 테스트 |
| --- | --- |
| RLE를 row-major로 인코드 | test_rle 2개, test_defects 3개 |
| 꼬리 2.5σ → 3.5σ | test_tail_marks_extremes_per_class |
| 꼬리 `ddof=1` → `ddof=0` | test_tail_marks_extremes_per_class |
| 하한을 반올림해 비교 | test_tail_compares_with_unrounded_bound, test_extract_uses_train_split_only |
| 8-연결 → 4-연결 | test_diagonal_touch_is_one_component |
| FFT 저주파 반경 `//4` → `//3` | test_features_match_aroma |
| `DARK_THR` 20 → 0 | test_black_left_area, test_dark_and_defect_per_cell |
| 빈 경우를 결함 이미지에 적용 | test_real_defect_scores_above_empty |
| 결함 셀을 히스토그램에 포함 | test_histograms_skip_dark_and_defect_cells |
| smoke 출력의 `keys` 1칸, `area` 1행 변조 | test_cells_and_edges, test_defects_csv |

## 확인하지 않은 것
- Colab 노트북 실행(JSON과 Python 문법만 확인). `REPO_URL`, Drive 경로는 사용자가 채운다.
- 전체 데이터의 steel, cells, empty, groups 단계.

로그: `evidence/20261229_01/logs/` (git 제외).
