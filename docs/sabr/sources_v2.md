# SABR 원고 v2 수치 출처표

- 대상 : `/research` "Two Ways to Win: What a Single Stuff Grade Hides" (2026-12-16 공개, 12-17 개정)
- 실행 : `experiments/sabr_validation_v2.py` → `outputs/sabr_v2/` (2026-12-17, 374초, exit 0). anaconda Python 3.12.
- 모델 : CHIN v3.1-Lite E20-F, checkpoint sha16 `11873ec4e7954c8a`, seed 42. 재학습하지 않았다. `models/**` 도 건드리지 않았다.
- 표본 : 정규시즌 eligible 투구다. eligible 은 점수가 매겨진 투구를 뜻한다(`sp.is_unscored` 가 아님). waste 영역 볼, 몸에 맞는 공, 추적값 결측 투구는 빠진다. 그룹 크기, 구위 평균, 실제 결과를 모두 같은 eligible 표본에서 계산한다(v1 은 그룹 크기와 결과를 전체 행으로 계산했다).
  - eligible 투구 수 : 2024년 626,000 · 2025년 630,717 · 2026년 613,643
- 숫자 대조 : `experiments/sabr_check_numbers.py` 가 `web/lib/research.ts` 의 모든 수치를 CSV 와 표시 자릿수로 비교한다. 결과는 **956개 중 956개 일치**다(외부 기준 추가 후).
- 자체 모델 비교는 LightGBM v4 만 쓴다(사용자 결정, HOF-Net 제외). v2 스크립트는 HOF-Net-R 값도 계산하지만 원고에는 쓰지 않는다.
  - 실행법은 스크립트 docstring 에 있다. 순서는 tsc 로 research.ts 를 CommonJS 로 컴파일 → node 로 JSON 덤프 → python 대조다.

## 1. 원고 위치 → `research.ts` 키 → 출처

| 원고 위치 (영어판 절) | `research.ts` 키 | 출처 (`outputs/sabr_v2/`) |
|---|---|---|
| 머리 · 3절 표본 수 | `pitches`, `groups2026` | `summary.json` n_pitches_eligible, groups_2026_100/300 |
| 4절 기준 점수 49.4 | `baseGrade` | `summary.json` S0 (기준 투구 64개의 평균 점수) |
| 4절 분해 오차 | `check` | `log.txt` (\|점수 − S0 − (D_W + D_C)\| 최대 1.41e-3, \|pred − (1−π̂)μ̂\| 최대 3.0e-4) |
| 1절 Meyer · Bassitt 표, 막대 그림 | `cases.meyer`, `cases.bassitt` | `case_pairs_2026.csv` |
| 1절 스위퍼 쌍 4개 | `cases.sweeperPairs` | `case_pairs_2026.csv` |
| 7절 요인 묶음 기여, 물리량, 가장 큰 조합 | `cases.factors`, `cases.physics`, `cases.topSets` | `case_pairs_2026.csv` (lfc_*, ph_*, top_sets) |
| 5절 타당성 표 (2026 · 2024 · 2025 검증 1개월) | `validity` | `metrics_validity.csv` |
| 5절 Δρ 와 95% 구간 | `delta` | `metrics_validity_delta_2026.csv` |
| 5절 안정성 · 다음 시즌 예측 (forward 2025→26 · retro 2024→25) | `stability`, `predictive` | `metrics_stability_predictive.csv` |
| 5절 반분 신뢰도와 K | `splitHalf` | `metrics_split_half_2026.csv` (within_pitch_type = True) |
| 5절 실측 안정화 곡선 | `curve` | `stability_curve_2026.csv` |
| 4절 · 5절 헤드 원출력 π̂ · μ̂ | `heads` | `summary.json` heads, `head_calibration_2026.csv` |
| 5절 경로 타당성 (전체 · 구종 안 · 구종별) | `pathValidity` | `path_validity_within_type_2026.csv`, `path_validity_by_type_2026.csv` |
| 6절 경로 크기 (SD, 상관) | `pathSize` | `summary.json` path_size |
| 6절 경로 산점도 655점 | `paths` (`web/lib/research_paths.json`) | `chart_paths.json` |
| 6절 다음 시즌 경로 표 | `nextSeason` | `path_next_season_2025_2026.csv`, `summary.json` year_over_year_2025_2026 |
| 6절 같은 점수 다른 구성 (회귀, 삼분위, 쌍) | `sameGrade` | `same_grade_regression.csv`, `same_grade_terciles_2026.csv`, `same_grade_pairs_2026.csv`, `summary.json` pairs |
| 6절 리더보드 | `leadersWhiff`, `leadersContact` | `leaders_whiff_path_2026.csv`, `leaders_contact_path_2026.csv` |
| 7절 상호작용 상위 8 | `interactions` | `interactions.csv` |
| 8절 구종별 표 | `pitchTypes`, `targetCheck` | `by_pitch_type.csv`, `summary.json` sinker_bias_grade_pts |
| 8절 스윙 결과별 run value | `swingRV` | `swing_rv_decomposition_2026.csv` |
| 8절 싱커 안 상관 | `sinkerWithin` | `summary.json` sinker_within |
| 8절 타구 억제가 좋은 싱커 | `sinkersBest` | `sinkers_best_contact_2026.csv` |
| 9절 반례 | `counter` | `counterexamples_2026.csv`, `summary.json` counterexample_summary |
| 10절 2026 좌표 민감도 | `sensitivity` | `sensitivity_2026_coords.csv`, `sensitivity_2026_coords_by_type.csv`, `summary.json` sensitivity |
| 5절 공개 구위 점수와 비교 (Stuff+ · PitchingBot) | `benchmark` | `benchmark_fg_2026.csv` (헤드 π · μ 행 포함), `benchmark_fg_partial_2026.csv`, `benchmark_fg_bins_2026.csv`, `benchmark_fg_summary.json` (`experiments/sabr_benchmark_fg.py`) |
| 5절 Stuff+ 가 같은 쌍 (v2.1) | `benchmark.pairs` | `benchmark_fg_pairs_2026.csv`, `benchmark_fg_summary.json` pairs |
| 5절 · 9절 사례의 외부 점수 (v2.1) | `benchmark.cases` | `benchmark_fg_summary.json` cases |
| 8절 구종 간 위치 (v2.1) | `benchmark.byType` | `benchmark_fg_by_type_2026.csv` |
| (원고 밖) 그룹별 전체 값 | - | `groups_2026_all.csv` (4MB, 다른 표의 원천) |

## 2. v1 → v2 주요 수치 변화
v1 은 `outputs/sabr/`, v2 는 `outputs/sabr_v2/` 이다. 변화는 대부분 표본 정의를 통일한 결과다. v2 는 그룹 크기와 결과를 eligible 투구로 센다. 그래서 그룹 수가 줄고 whiff% 가 조금 바뀐다. 모델 간 순서는 모든 행에서 그대로다.

| 지표 | v1 | v2 |
|---|---|---|
| 2026 그룹 수 (100구+) | 1,991 | 1,792 |
| 2026 whiff% ρ : CHIN / LGBM / HOF | .768 / .748 / .732 | .789 / .768 / .753 |
| 2026 xwOBAcon ρ : CHIN / LGBM / HOF | −.150 / −.184 / −.193 | −.154 / −.189 / −.190 |
| 2024 whiff% ρ : CHIN / LGBM / HOF | .770 / .737 / .730 | .784 / .753 / .740 |
| 2025 검증 1개월 whiff% ρ (그룹 수) | .756 / .717 / .698 (341) | .732 / .699 / .694 (256) |
| 다음 시즌 whiff% ρ 2025→26 (forward) : CHIN / whiff% 자신 | .791 / .803 (1,230) | .807 / .811 (1,113) |
| 다음 시즌 whiff% ρ 2024→25 (retro) : CHIN / whiff% 자신 | .816 / .805 (1,181) | .826 / .822 (1,094) |
| 구위 해마다 r 2025→26 : CHIN | .942 | .941 |
| 반분 신뢰도 (구종 평균 제거) 구위 r · K | .974 · 4.6구 | .976 · 3.9구 |
| 반분 신뢰도 (구종 평균 제거) whiff% r · K | .477 · 89스윙 | .527 · 78스윙 |

- v1 의 "5구면 안정" 문장은 반분 r 에 r(n) = n/(n+K) 를 적용한 외삽이었다. v2 는 이것을 "신뢰도 모형 추정"이라고 밝힌다. 실측 곡선(`stability_curve_2026.csv`)도 함께 싣는다. 실측에서 서로 겹치지 않는 5구 두 표본의 구위 상관은 .82 다.
- forward 에서 CHIN 의 다음 시즌 whiff% ρ(.807)는 직전 whiff% 자신(.811)과 비슷하고 더 높지는 않다. v1 원고가 내세운 ".816 > .805"는 retrospective(2024→25, 모델이 2025 결과로 학습) 값이다. v2 는 이 값을 주 근거에서 뺐다.

## 3. 알려진 차이와 메모
- **타구 가치 재계산** : v2 스크립트가 RF 클래스 확률로 타구 가치 score 를 다시 계산했다. 2025 인플레이 2만 구에서 저장된 학습 타깃 `y3` 와 비교하면 r = .9969, 최대 |차| = 0.147 이다(완전히 같지는 않음). sklearn 버전 차이로 보인다. 원고의 자기 타깃 수치(8절 `targetCheck`, 9절 반례 `hit_value`)는 이 재계산 값을 쓴다. 결론 방향에는 영향이 없다.
- **분해 오차 1.41e-3** : 기준 점수 근처(\|Σ기여\| < 1e-4)에서는 점수 단위 비례 계수 k 대신 미분값을 쓴다(`export_web_data.score_factor`). 오차는 그 투구들에서 난다. 나머지 투구는 k 의 정의상 합이 정확히 맞는다.
- **(1−π̂)μ̂ ≠ pred** : 원고 표의 π̂, μ̂ 는 ensemble member 평균이다. 예측은 member 별 곱의 평균이다. 그래서 둘의 차이가 최대 3.0e-4 이다. 4절 표 설명에 적었다.
- **외부 기준 (12/17 추가)** : 자동으로 받지 못한 FanGraphs 2026 리더보드(Stuff+ · PitchingBot 구종별)를 사용자가 직접 내려받았다(`칼럼/Stuff_PitchingBot_FanGraph_261217.xlsx`, 커밋 안 함, FanGraphs 원값은 재배포하지 않음). MLBAM id 가 없어 이름으로 붙였다. 2026 100구+ 1,759개 중 1,758개(99.9%), 투수 593명이 붙었다. 이름이 겹치는 1명(Yunior Marte)은 뺐다. FanGraphs IP 와 우리 eligible 투구 수의 상관은 r .994 로 같은 시즌임을 확인했다. FanGraphs 는 스위퍼를 SL 에 넣으므로 SL · ST 를 합쳤다(188개 그룹). 그래서 그룹 수가 1,792 가 아니라 1,759 다.
- **2026 좌표** : 2026 plate_x/z 는 홈플레이트 가운데(y = 8.5/12 ft) 기준이다. 민감도 분석은 궤적으로 앞면(y = 17/12 ft) 좌표를 다시 구해 HAVAA 와 waste 를 다시 계산했다. ABS 고정 존(sz_top/bot)은 되돌릴 수 없어서 한계로만 적었다.
