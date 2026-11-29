---
paths:
  - ".github/**"
  - "ops.py"
  - "data_store.py"
  - "compute_shap.py"
  - "requirements.txt"
  - "data_status.json"
---

# 클라우드 운영 (무료, 로컬 PC 없이 동작)

- 구성 : GitHub Actions(공개 레포 무료) + Hugging Face 데이터셋 `elcax1/mlb-statcast`(공개) + Vercel Hobby(`stuff-lab`)
- **daily** (매일 15:00 KST) : 현재 시즌 최근 3일 Statcast 재수집 -> 경기 단위 교체 -> 바뀌었으면 현재 시즌 SHAP 증분 계산 + HOF 기여 증분(순열 표본 근사, `--approx`) -> export -> 시뮬레이터 시작점(`export_sim_starts.py`) -> 유사 검색 인덱스(`export_similar.py`) -> 배포 -> `data_status.json` 커밋
- **deploy** (main push) : HF 의 웹 데이터 스냅샷(`web_data/{web_id}/`)으로 빌드·배포. `web_id` = 3·4단계 모델 + `export_web_data.py` + `export_sim_starts.py` + `export_similar.py` + `stuff_pipeline.py` + `stuff_model.py` 해시 -> 모델·export 코드가 바뀌면 스냅샷이 없으므로 전 시즌 자동 재생성
- **SHAP 캐시** = 투구 키 + 피처 해시(`compute_shap.feature_hash`). 키·해시가 같은 투구는 재사용, 새 투구와 피처가 바뀐 투구만 계산 (`--incremental`)
  - 진행 중 시즌은 새 투구가 들어오면 그 투수의 주 패스트볼 평균이 바뀌어 시즌 전체 피처가 바뀜 -> 하루 약 12~14만 구 재계산 (daily, 25만 구 초과면 건너뛰고 그날은 Saabas)
  - **shap** (models push / 매월 / 수동) : 모델(`ops.py shap-plan` : LGBM + HOF) × 캐시 없는 시즌을 8조각 병렬 계산 -> 합치기 -> 해당 시즌 재생성. 처음 계산·모델 변경 후용. HOF 는 매월 현재 시즌의 근사 투구를 정확값으로 다시 계산
  - 클라우드는 CPU torch(`requirements.txt` 의 `torch==2.5.1+cpu`)로 HOF 를 계산한다. HOF 모델 파일에는 sklearn·LightGBM 객체를 넣지 않는다 (HAVAA 계수만 담은 `AngleAdjustedStuffModel(None, …)`) — 로컬과 클라우드의 sklearn 버전이 달라도 로드되도록
- `compute_shap.py` : 정확한 SHAP 캐시 계산 (`outputs/{모델 버전}/shap/`, 약 12시간 : 정규 `shap_{season}.npz` + 시범·포스트 `shap_{season}_extra.npz`). 없으면 export 가 Saabas 기여 사용
- `data_store.py` : 온라인 데이터 저장소 (HF Datasets : statcast 월별 parquet, SHAP 캐시, 웹 데이터 스냅샷)
- `ops.py` : 클라우드 운영 명령 (update / bootstrap / pull-web / push-web / pull-shap / push-shap / shap-todo)
- 워크플로 : daily(매일 갱신·배포) / deploy(push 시 배포) / shap(끝난 시즌 SHAP) / bootstrap(처음 적재)
- Secrets : `HF_TOKEN`, `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` (`web/.vercel/project.json`)
- 로컬에서 HF 데이터로 작업 : `MLB_DATA=store`, 캐시 위치 `MLB_CACHE`(기본 `data_cache/`), 테스트 저장소 `MLB_STORE=<폴더>`
- `requirements.txt` 버전은 모델을 학습한 로컬 환경과 같게 유지한다 (joblib 호환)
