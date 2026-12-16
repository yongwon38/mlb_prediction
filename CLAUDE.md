# CLAUDE.md — MLB 구위(Stuff) 지표 프로젝트

이 파일은 어느 컴퓨터에서 작업하든 동일한 틀로 작업하기 위한 프로젝트 규칙이다. 작업 시작 전 반드시 읽고 따른다.
항상 필요한 규칙만 여기 두고, 세부 규칙은 아래로 나눠 두었다.

| 위치 | 내용 | 읽히는 때 |
|---|---|---|
| `.claude/rules/pipeline.md` | 1~4단계 상세 정의, 모델 인터페이스, 모델 버전 표, 노트북·실험 실행 | 파이프라인·모델·노트북·실험 파일 작업 시 |
| `.claude/rules/web.md` | export 스크립트, 웹 앱, 대체 모델(HOF) 표시 | `web/**`, `export_*.py` 작업 시 |
| `.claude/rules/cloud-ops.md` | GitHub Actions·HF·Vercel 운영, SHAP 캐시 | `.github/**`, `ops.py`, `data_store.py`, `compute_shap.py` 작업 시 |
| `.claude/rules/column.md` | 해외 MLB 사이트 투고용 영어 칼럼 작성 (`칼럼/`, 커밋 안 함) | `칼럼/**` 작업 시, 칼럼·기고 요청 시 |
| `.claude/skills/work-log` | 업무일지 형식·작성 절차 | 업무일지를 쓸 때 |
| `.claude/skills/push-impact` | push 전 배포 영향(재생성·SHAP 재계산) 점검 | 커밋·push·병합 직전 |

## 1. 프로젝트 목적
- tjStuff+ 처럼 **타석 정보(타자·카운트·상황·로케이션) 없이 투구 물리량만으로 "구위 자체의 위력"을 평가**하는 지표를 만든다.
  - 참조 : tjStuff+ v3.0 — https://medium.com/@thomasjamesnestico/modelling-tjstuff-v3-0-10b48294c7fb
- 데이터 출처 : `pybaseball` (Statcast). 로컬 캐시 `games_25_final.pkl`(2025 전체 시즌), `games_24.pkl`(2024), `games_26.pkl`(2026, 웹 out-of-sample 점수용).
  - `games_25.pkl` 은 2025-06-30 까지만 있으므로 전체 시즌 분석에는 `games_25_final.pkl` 을 사용한다.

## 2. 파이프라인 요약 (변경 시 사용자와 협의, 상세는 `.claude/rules/pipeline.md`)
1. 타구결과 예측 (다중분류 0 아웃 / 1 1루타 / 2 2·3루타 / 3 홈런, 인플레이 타구만, OOF 예측)
2. 타구질 score 0~1 : `E = P1 + 2·P2 + 3·P3` → `BetaPPF(GammaCDF(E))`
3. 구위 모델 : 투구 물리량 → 타구질 score (**로케이션·카운트·타자 정보 제외**, 좌투는 수평 성분 반전, 헛스윙 y = 0)
4. 최종 구위 20~80 : 부호 반전 → ECDF → 표준정규 z → `50 + 10z`, waste 볼 제외
- 현재 모델 : 웹 기본 표시 = **HOF-Net-R 시드 42 단일**(`models/hof_r`), 데이터 기준 = **LGBM v4**(`models/v4`). 새 버전은 기존 산출물을 덮어쓰지 않고 `models/vN/`, `outputs/vN/` 에 저장
- 새 모델 비교는 반드시 동일 split·동일 표본·동일 지표로

## 3. 데이터 규칙
- **모델 학습·검증·리그 기준값은 정규시즌만** (`game_type == 'R'`, `load_regular_season`). 포스트시즌(F/D/L/W)·시범경기(S) 제외
- **검증셋 = 정규시즌 마지막 1개월, 학습셋 = 그 이전** (2025 : 검증 2025-08-29 ~ 09-28)
- 구종 결측, `FA`/`CS`/`PO`/`UN` 구종은 3단계에서 제외
- 데이터 로드 순서 : 로컬 pkl -> 없거나 `MLB_DATA=store` 면 HF 데이터셋 -> 둘 다 없으면 pybaseball (`stuff_pipeline._read_raw`)

## 4. 코드/폴더 규칙
```
stuff_pipeline.py / stuff_model.py / hof_net*.py   파이프라인·모델 인터페이스 (루트 고정)
export_*.py / compute_shap.py / ops.py / data_store.py / build_hof_web_model.py   CI 가 직접 실행 (루트 고정)
notebooks/        파이프라인 실행 노트북 (stuff_pipeline_YYMMDD.ipynb)
experiments/      검증·비교 실험 스크립트 -> 산출물 outputs/<실험>/
models/ outputs/  학습된 모델 / 예측·지표·그림
paper/            논문 초안
web/              Next.js 분석 페이지 (static export, Vercel)
monitoring/       모니터링용 1·2단계 모델 (feature/monitoring 작업, 커밋 안 함)
docs/             [커밋 안 함] 개인 문서 : references/ reports/ plans/ specs/
archive/          [커밋 안 함] 이전 작업물 legacy/, OneDrive 충돌 사본
games_*.pkl       로컬 Statcast 캐시 (루트 고정)
data_cache/ web_cache/   HF 데이터·선수 이름 캐시 (커밋 안 함)
업무일지/          업무일지_YYYYMMDD.md
칼럼/              [커밋 안 함] 해외 사이트 투고용 영어 칼럼 원고 (규칙 .claude/rules/column.md)
.github/workflows/  daily / deploy / shap / bootstrap
data_status.json  데이터 기준일 (daily 가 커밋)
```
- **절대경로 금지** — 프로젝트 루트 기준 상대경로만 사용 (OneDrive 동기화, 다른 PC 대응)
- 난수 seed = 42 고정
- 기존 파일(`archive/legacy/` 의 `modelling*.ipynb`, `preprocess_hits.py` 등 이전 작업물)은 사용자 요청 없이 수정하지 않는다.
- 루트에는 파이프라인 모듈·CI 가 직접 실행하는 스크립트만 둔다 (`.github/workflows/deploy.yml` paths 와 import 가 루트 경로에 의존). 새 실험은 `experiments/`, 개인 문서는 `docs/` 에 둔다
- 환경 : Python 3.12, pandas, numpy, scipy, scikit-learn(≥1.4, RF 결측 네이티브 지원), lightgbm, shap, matplotlib, pyarrow, pybaseball

## 5. Git 규칙
- 원격 레포 : https://github.com/yongwon38/mlb_prediction (공개 레포, 브랜치 `main`)
- 다른 PC 에서는 `git clone` 후 작업하고, 작업 시작 전 `git pull` 로 최신화한다.
- `.gitignore` 는 **화이트리스트 방식**이다. 데이터(`*.pkl`), `.env`, `outputs/*.parquet`, 개인 PDF·기존 작업물은 절대 커밋하지 않는다.
  - 모델은 **웹 모델(`models/v4/`)·예비(`models/v3_h4/`)·직전 웹 모델(`models/v3/`, `models/v2/`)만 커밋**한다 (클라우드 배치가 git 의 모델로 점수를 매김). 웹 모델 버전을 바꾸면 `.gitignore` 의 `models/...` 줄도 함께 바꾼다
  - 새로 추적할 파일(새 노트북, 모듈 등)은 `.gitignore` 에 `!/파일명` 을 추가해 허용한다.
  - 커밋 전 `git status` 로 스테이징 목록을 반드시 확인한다.
- **main push 는 자동 배포된다.** 모델·export 코드 변경은 전 시즌 재생성·SHAP 재계산(수 시간)을 일으키므로 push 전에 `push-impact` 스킬로 점검한다
- 하루 작업이 끝나면 업무일지 작성 → 커밋 → push.

## 6. 업무일지 규칙 (필수)
- **매일 작업이 완료되면 그날의 작업 내용을 `업무일지/업무일지_YYYYMMDD.md` 파일로 저장한다.** 같은 날 여러 번 작업하면 같은 파일에 섹션을 추가한다. 형식은 `work-log` 스킬
- 새 세션을 시작하면 가장 최근 업무일지를 먼저 읽고 이어서 작업한다.
