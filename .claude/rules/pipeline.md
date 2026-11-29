---
paths:
  - "stuff_pipeline.py"
  - "stuff_model.py"
  - "hof_net.py"
  - "hof_net_r.py"
  - "build_hof_web_model.py"
  - "compute_shap.py"
  - "notebooks/**"
  - "experiments/**"
  - "models/**"
  - "paper/**"
---

# 구위 파이프라인 상세 (변경 시 사용자와 협의)

## 1단계 — 타구결과 예측 모델 (다중분류)
- 설명변수 : 타구방향(spray angle, `hc_x`/`hc_y` 로 계산), 타구속도(`launch_speed`), 발사각(`launch_angle`), 공격각도(`attack_angle`)
- 목적변수 : 0 = 아웃 / 1 = 1루타 / 2 = 2루타·3루타 / 3 = 홈런
  - 실책(`field_error`), 희생타, 야수선택, 병살 등 나머지 인플레이 결과는 아웃(0)
- 모델 : 설명변수가 적으므로 RandomForest / DecisionTree 등 단순하고 설명력 좋은 모델
- 학습 표본 : 인플레이 타구(`type == 'X'`)만. 파울 타구와 타격이 없는 투구는 제외, **파울플라이아웃은 포함**(Statcast 에서 `hit_into_play` 로 기록됨). `truncated_pa`, `catcher_interf` 제외
- 3단계 y 로 쓰일 학습셋 예측은 과적합 방지를 위해 Out-of-Fold 예측을 사용

## 2단계 — 타구질 score (0~1)
- 예측확률의 기대값 `E = P1 + 2·P2 + 3·P3` (0~3 실수)
- E 가 따르는 **Gamma 분포를 추정**하고 이를 **Beta 분포로 변환**해 0~1 로 매핑 : `score = BetaPPF(GammaCDF(E))`
  - Beta 모수는 E/3 의 적률법 추정. 변환 모수는 학습셋에서만 추정

## 3단계 — 구위 모델 (투구 → 타구질 score)
- 설명변수 : 해당 타구 결과에 대응되는 투구 데이터 (**로케이션 `plate_x`/`plate_z`, 카운트, 타자 정보 제외**)
  - 구속, 무브먼트(`pfx_x`/`pfx_z`), 릴리스 포인트, 익스텐션, 회전수·회전축, 팔각도, 초기 속도/가속도, 구종, 투구손, 주 패스트볼 대비 구속·무브먼트 차이
  - 좌투는 수평 성분 부호를 반전해 우투 기준으로 정규화
  - v2 : 위 변수 + **VAA·HAA**(홈플레이트 도달 진입각, `sp.approach_angles`, 원값). VAA 는 plate_z 와 상관 0.75 로 높이 정보가 섞임
  - **v3(2026-10-10, 직전 웹 모델)** : 초기 속도·가속도(`vx0`·`vy0`·`vz0`·`ax`·`ay`·`az`)와 원값 VAA·HAA 를 **제외**하고 **HAVAA**(높이 보정 VAA = vaa − (a + b·plate_z), 구종별 선형회귀 잔차, Chamberlain 'VAA Above Average')를 추가
    - 이유 : 궤적 초기값·가속도는 릴리스 위치와 합치면 홈플레이트 도달 위치를 물리식으로 그대로 재현(R² 0.99998) → 모델이 로케이션을 몰래 학습 (존 밖 볼 고득점). 실험 : `notebooks/stuff_pipeline_261010*.ipynb`, 업무일지 2026-10-10
    - 보정 계수는 모델 객체(`stuff_model.AngleAdjustedStuffModel`)에 저장. 모델 입력은 원값 `vaa`·`plate_z`(보정에만 사용)
    - 예비 `v3_h4` : v3 + 보정 HAA(구종 × 투구손별 plate_x·release_pos_x 선형 잔차). `export_web_data.MODEL_VERSION = 'v3_h4'` 로 전환 가능 (개별 투구 좌우 위치 누수가 커서 미사용)
    - HAVAA 계수는 `stuff_model.fit_group_coef` : 500구 이상 구종은 자체 회귀, 적은 구종(너클볼·스크루볼)은 공통 기울기 + 자체 절편, 그 외 공통 계수 → **HAVAA 결측 없음** (트래킹 없는 투구는 점수 제외, `sp.is_no_tracking`)
  - **v4(현재 웹 모델, 2026-10-11)** : v3 에서 **구종(`pitch_type`) 변수 제외** (14개 변수). 구종은 HAVAA 계수 선택에만 쓰고 LGBM 에는 넣지 않는다. v3 하이퍼파라미터로 학습 (검증 ρ whiff 0.719 → 0.717, 근거 중 구종·투구손 비중 25% → 6%). 웹 마지막 요인 이름은 '투구손'. 실험 : `outputs/hofnet_nopt/`, 업무일지 7-10·7-11
- 학습 표본 : 1단계와 동일(파울·미타격 제외) + **헛스윙 투구는 포함하며 y = 0**
  - v1 은 루킹 삼진도 y = 0 으로 포함했으나 **v2 부터 루킹 삼진은 제외** (`build_stuff_dataset(..., include_looking_k=False)`)
- 모델 : **베이스라인은 LGBM**. 사용자가 추후 3단계 모델을 직접 만들어 교체할 예정이다.
  - 교체 지점은 `stuff_pipeline.fit_stuff_model(X_tr, y_tr, X_es, y_es) -> model(.predict)` 하나로 유지한다.
  - 웹·SHAP 캐시에 쓰려면 모델이 `stuff_model.py` 인터페이스(`predict`, `categories`, `explain(X, exact) -> (기여, 기준값)`, `method`)를 갖춰야 한다. `기준값 + 기여 합 = 예측`이 정확히 성립해야 구위 산출 근거가 표시된다. LGBM 은 불러올 때 `LGBMStuffModel` 로 감싸고(TreeSHAP / Saabas), 커스텀 모델(예 : HOF-Net)은 이 메서드를 갖춘 객체를 `stage3_stuff_lgbm.joblib` 로 저장하면 그대로 쓰인다
  - 새 모델과 비교할 때는 반드시 동일 split, 동일 표본, 동일 지표(RMSE/MAE/R², 분위별 실제값, 검증기간 whiff% 상관)를 사용한다.
  - **대체 모델(웹에서 선택)** : `export_web_data.ALT_MODELS = {'hof': 'hof_r'}`. 저장 형식·웹 표시 방식은 `.claude/rules/web.md`
  - HOF-Net-R 근거 = 8개 요인 그룹 **interventional Shapley** (`hof_net_r.HOFNetRStuffModel`, 배경 리그 투구 8개). 정확값은 256 coalition 전부(GPU 약 100초/1만 구, CPU 4스레드 약 10배), 근사는 순열 4개 표본(같은 base, 약 1/9 계산량). 캐시는 `compute_shap.py --model hof_r` (`outputs/hof_r/shap/`, 투구별 `exact` 표시)
  - 튜닝은 학습셋 내부 홀드아웃(학습셋 마지막 2주)으로만 수행하고 검증셋은 최종 평가에만 사용한다.

## 4단계 — 최종 구위 score (20~80)
- 3단계 예측값(낮을수록 좋은 구위)을 부호 반전 → 학습기간 투구의 ECDF → 표준정규 분위수 z → `50 + 10z`, [20, 80] clip
- 중앙값 50, 50 을 기준으로 대칭
- **Waste 볼 점수 제외 (v2)** : 볼 판정(`ball`/`blocked_ball`)이면서 Savant Waste 존(|plate_x| > 20in, 또는 정규화 존 1.5~3.5ft 위아래 10in 바깥)인 투구는 점수 NaN (`sp.is_waste_ball`). 스케일러도 waste 볼 제외 투구로 적합. 웹 분포도에는 표시하되 점수·집계에서 제외

## 모델 버전
| 버전 | 노트북 | 모델 / 산출물 | 비고 |
|---|---|---|---|
| v1 | `notebooks/stuff_pipeline_260929.ipynb` | `models/`, `outputs/` | 베이스라인 |
| v2 | `notebooks/stuff_pipeline_261005.ipynb` | `models/v2/`, `outputs/v2/` | VAA·HAA, 루킹삼진 제외, waste 볼 제외 (되돌리기용으로 보관) |
| v3 | `notebooks/stuff_pipeline_261010_v3.ipynb` (실험 `notebooks/stuff_pipeline_261010*.ipynb`, 수정 `notebooks/stuff_pipeline_261011_v3fix.ipynb`) | `models/v3/`, `outputs/v3/` | 궤적 초기값·가속도·원값 진입각 제외 + HAVAA (되돌리기용으로 보관) |
| v3_h4 | 위와 같음 | `models/v3_h4/` | v3 + 보정 HAA. 예비 (미사용) |
| v4 | `notebooks/stuff_pipeline_261011_v4.ipynb` | `models/v4/`, `outputs/v4/` | v3 − 구종 변수. **데이터 기준 모델** (`export_web_data.MODEL_VERSION`, 웹 id `lgbm`, 접미사 없는 집계 파일). 2026-11-21 부터 웹에서는 `?model=lgbm` 으로만 표시 |
| hof_r | `experiments/hofnet_r_experiment.py` → `build_hof_web_model.py` | `models/hof_r/`, `outputs/hof_r/` | HOF-Net-R P4(ZIB) **시드 42 단일** (2026-11-27~, 구위 시뮬레이터 브라우저 추론과 맞추려고 10/16 시드 42–46 앙상블에서 교체, `build_hof_web_model.py --seeds 42`), v4 와 같은 입력. **웹 기본 표시 모델** (2026-11-21~, `web/lib/model.ts` `DEFAULT_MODEL = "hof"`, 선택 버튼 숨김 `SHOW_MODEL_PICKER = false`). 데이터상으로는 대체 모델 (`export_web_data.ALT_MODELS`, 웹 id `hof`). 검토 : `experiments/model_choice_analysis.py`, 업무일지 2026-10-16 |
- 새 버전은 기존 산출물을 덮어쓰지 않고 `models/vN/`, `outputs/vN/` 에 저장

## 실행
- 노트북은 루트 기준 상대경로를 쓰므로 다시 실행할 때는 작업 디렉터리를 루트로 (첫 셀 앞 `%cd ..`). 실행 확인 : `jupyter nbconvert --to notebook --execute --inplace <노트북>`
- 실험 스크립트는 맨 위 `import _root` 가 루트를 import 경로·작업 디렉터리로 맞춤 -> `python experiments/<스크립트>.py`, 산출물은 `outputs/<실험>/`
- 노트북 커밋 전 로컬 절대경로가 찍힌 stderr 출력이 있으면 제거한다 (공개 레포)
