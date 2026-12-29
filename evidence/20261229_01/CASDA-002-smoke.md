# CASDA-002 smoke 요약 (20261229_01)

## 결론
- T1 전체 데이터 완료 기준 **미충족**: `tail != low` 13,606개 (기대 13,608), C2 하한 414.649px (기대 413±1). 결정 필요.
- `--limit 200` 전 단계 완료, `pytest` 26/26 통과 (contract 검사 6개 포함, `CASDA_SMOKE_OUT` 지정).

## smoke (`--limit 200`, 저장소 밖 임시 OUT)
| 단계 | 입력 | 출력 | 시간(초) |
| --- | --- | --- | --- |
| defects | 200 | 614 | 12.7 |
| steel | 400 | 400 | 6.2 |
| cells | 400 | 40000 | 43.0 |
| empty | 614 | 460 | 29.0 |
| groups | 400 | 30 | 5.8 |

- ��밪 ����: ��� �ƴ�(match=null). low ���� 604�� {'1': 106, '2': 11, '3': 444, '4': 43}
- 확인: 재실행 시 전 단계 건너뜀, `--force --only groups` 재생성, `--limit` 산출물이 있는 OUT에 전체 실행 시 중단.

## 전체 데이터 `defects` 단계 (243.8초, 결함 13,876개)
| class | 기대 수 | 실측 수 | 기대 하한 | 실측 하한 |
| --- | --- | --- | --- | --- |
| C1 | 2,071 | 2,071 | 171 | 171.146 |
| C2 | 218 | 218 | 413 | 414.649 |
| C3 | 9,995 | 9,993 | 97 | 97.155 |
| C4 | 1,324 | 1,324 | 142 | 141.819 |

- 원인: 구현은 plan 문구대로 `ddof=0`, `면적 < 10^(μ−2.5σ)`(실수 비교). 기대값은 `ddof=1`로 구한 하한을 정수 px로 반올림한 값(171.075→171, 413.143→413, 97.138→97, 141.619→142)과 네 개 모두 일치한다 (추정: 원 계산 코드는 저장소에 없음).
- `ddof=1` + `면적 < round(10^(μ−2.5σ))`이면 13,608개(2,071 / 218 / 9,995 / 1,324)가 나오는 것을 별도 계산으로 확인했다. 차이 2개는 C3 면적 97px 결함이다.

## 깨뜨려 확인한 검사 (모두 테스트 실패 후 원복)
| 바꾼 것 | 실패한 테스트 |
| --- | --- |
| RLE를 row-major로 인코드 | test_rle 2개, test_defects 3개 |
| 꼬리 2.5σ → 3.5σ | test_tail_marks_extremes_per_class |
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
