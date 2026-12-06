# [Claude Code 작업 지시서] Stuff Lab AI 엔지니어 역량 기능 4종 구현 (비용 $0 아키텍처)

이 문서는 `stuff-lab` (`https://stuff-lab.vercel.app/`) 저장소에 4가지 핵심 AI/MLOps 기능을 추가하기 위한 클로드 코드(Claude Code) 전용 실행 명세서입니다. 아래의 원칙과 단계별 지침을 준수하여 코드를 분석·구현·검증하세요.

---

## 0. 핵심 제약 사항 및 공통 원칙 (필수 준수)

1. **정적 사이트 제약 (`output: "export"`)**:
   - 웹(`next.config.ts`)은 정적 빌드 구조이므로 런타임 서버 함수나 클라이언트 단의 외부 유료 API 직접 호출을 절대 추가하지 마세요.
   - 모든 기능은 **① 파이프라인에서 사전 계산한 정적 JSON 배포** 또는 **② 브라우저 내 추론(Client-side Inference)**으로만 구현합니다.
2. **완전 무과금($0) 원칙**:
   - 외부 비용이 발생할 수 있는 **④ LLM 스카우팅 리포트**는 유료 API(Claude 등) 대신 **결제 수단이 등록되지 않은 무료 클라우드 API 풀(Google Gemini Free Tier + Groq Cloud Free Plan)**을 결합한 자동 폴백 라우터와 마이크로 배칭으로 구현합니다.
3. **운영 모델 보호**:
   - 현재 운영 중인 구위 모델(`models/v4`) 아티팩트는 어떠한 자동화 스크립트로도 직접 덮어쓰거나 교체하지 않습니다.
4. **작업 순서 및 브랜치 전략**:
   - 기능별 별도 브랜치(`feat/model-monitor`, `feat/stuff-simulator`, `feat/similar-pitch`, `feat/llm-reports`)에서 작업하고 로컬 검증 및 테스트 통과 후 병합합니다.
   - 권장 진행 순서: **① 모델 모니터링·재학습 게이트 $\rightarrow$ ② 구위 시뮬레이터 $\rightarrow$ ③ 유사 투구 검색 $\rightarrow$ ④ LLM 스카우팅 리포트 (무료 풀 기반)**

---

## 1. [기능 ①] 모델 모니터링 · 재학습 게이트

2026 신규 데이터에서 운영 모델(v4)의 성능·입력 분포를 매주 자동 측정하고, 재학습 후보(Challenger)는 통계 기준을 통과할 때만 '교체 권고'를 출력합니다.

### 1.1 구현 명세
| 구성 요소 | 상세 구현 내용 | 재사용 모듈 |
| --- | --- | --- |
| `monitor.py` (신규) | 주(ISO week)별 · 누적 지표 계산 $\rightarrow$ `web/public/data/monitor.json` 생성 | `stuff_pipeline.build_hit_dataset`, `GammaBetaCalibrator`, `build_stuff_dataset`, `StuffScaler` |
| 성능 지표 | 3단계 RMSE·$R^2$, 투수$\times$구종(100구 이상) $\rho$(구위, whiff%)·$\rho$(구위, xwOBAcon) | `hofnet_review_experiment.py`의 `group_table`·`evaluate` |
| 드리프트 | 피처 14개 PSI (2025 학습 분포 10분위 기준), 구위 평균·60+ 비율 | `models/v4/features.json` |
| 기준선 및 경보 | 2025 검증 기간 값 + 투수 군집 bootstrap 95% CI (1,000회). $\text{PSI} > 0.2$ 또는 $\rho$가 기준선 CI 하한 미만이면 `warn` 플래그 기록 | 기존 bootstrap 로직 |
| `retrain_gate.py` (신규) | Challenger = v4 레시피로 2025 + 2026(최근 4주 제외) 학습 후 Champion(v4)과 최근 4주 holdout 비교 $\rightarrow$ `gate.json` + `outputs/gate/{date}.md` 저장 (내부 보관용) | `stuff_pipeline.fit_stuff_model` |
| 판정 규칙 | $\Delta\rho(\text{whiff})$ CI 하한 $> 0$ 이고 RMSE 악화 없음 $\rightarrow$ `'교체 권고'`, 그 외 `'유지'` (모델 파일 자동 교체 금지) | — |
| 워크플로 | `daily.yml`의 웹 데이터 생성 다음 단계에 monitor 추가(주 1회 계산, 나머지 요일 스킵), `gate.yml` 신규 생성(매월 1일 + `workflow_dispatch`) | 기존 `ops.py` 흐름 |
| 웹 `/model` (신규) | 모델 카드(데이터·피처·학습 기간·검증 지표·한계), 주별 $\rho$·RMSE 라인 차트 + CI 밴드, PSI 상위 피처, 최근 게이트 요약 배지 | `recharts`, `Section`, `StuffBadge` |

### 1.2 검증 및 완료 기준
- [ ] `monitor.py` 로컬 실행 시 2026 누적 $\rho$가 기존 리포트 수치와 $\pm 0.005$ 이내로 일치하는지 확인.
- [ ] `retrain_gate.py`에서 2025 동일 데이터로 Champion vs Challenger 비교 시 `'유지'` 판정이 나오는지 확인.
- [ ] 비시즌(11~2월) 신규 데이터 부재 시 에러 없이 `'갱신 없음'` 상태로 렌더링되는지 확인.

---

## 2. [기능 ②] 구위 시뮬레이터 (브라우저 추론)

구속·IVB·팔 각도 등을 조정하면 브라우저에서 즉시 구위 점수와 요인 기여도를 추론하는 What-If 도구입니다.

### 2.1 구현 명세
| 구성 요소 | 상세 구현 내용 |
| --- | --- |
| `export_sim_model.py` (신규) | `models/v4/stage3_stuff_lgbm.joblib` (1.7MB) $\rightarrow$ `booster.dump_model()` $\rightarrow$ 트리 배열 JSON `web/public/data/sim/v4.json` 내보내기 |
| 스케일러 압축 | `stage4_stuff_scaler.joblib` (4.2MB, 학습 예측 ECDF) $\rightarrow$ 2,001개 분위 테이블로 압축 후 선형 보간 적용 |
| 입력 메타데이터 | `models/v4/features.json`의 14개 피처, 구종별 1·5·50·95·99 분위(슬라이더 범위 제한 및 기본값), `p_throws` 범주 코드 포함 |
| `web/lib/gbdt.ts` (신규) | 트리 순회 추론, objective 변환, 경로 기반 기여도(Saabas 방식 — 화면에 `'근사 기여도'` 명시 및 요인 그룹 단위 합산 표시) |
| 파생 피처 계산 | `velo_diff`·`ivb_diff`·`hb_diff`는 사용자의 '주 패스트볼' 입력칸 값과의 차이로 실시간 계산, `vaa_aa`(HAVAA)는 직접 입력 |
| `scripts/sim_parity.mjs` (신규) | Python 예측 1,000건 vs TypeScript(`gbdt.ts`) 예측 패리티 테스트 스크립트 |
| 웹 `/simulator` (신규) | 시작점 = 리그 구종 평균 또는 특정 투수의 구종(투수 페이지 구종 표에서 쿼리 파라미터로 연결). 출력 = 구위(`StuffBadge`), 구종 내 퍼센타일, 요인 그룹 기여(`ContribBars.tsx`), 시작점 대비 변화량. 구종별 1~99 분위 밖 입력이나 물리적 비현실 조합 시 경고 배지 표시 |

### 2.2 검증 및 완료 기준
- [ ] `sim_parity.mjs` 실행 결과 3단계 예측 최대 오차 $< 10^{-6}$, 최종 구위 점수 최대 오차 $< 0.05$점 달성.
- [ ] 모델 JSON gzip 압축 크기 수 MB 이내, 슬라이더 조작 후 화면 반영 지연 $< 50\text{ ms}$ 확인.
- [ ] 실제 투구 샘플 20개를 입력하여 사이트에 배포된 기존 정적 점수와 일치하는지 확인.

---

## 3. [기능 ③] 유사 투구 검색 (신경망 임베딩 활용)

새 학습 없이 기존 `models/hof_r` 아티팩트의 인코더 표현을 추출하여 '이 구종과 가장 비슷한 리그 구종'을 검색하고, 원 피처(Raw Features) 기준선과 정량 비교합니다.

### 3.1 구현 명세
| 구성 요소 | 상세 구현 내용 |
| --- | --- |
| `pitch_embeddings.py` (신규) | `hof_net_r.encode_all`로 투구별 임베딩 추출 $\rightarrow$ 투수$\times$구종(100구 이상) 평균 $\rightarrow$ $L_2$ 정규화 |
| 기준선 (Baseline) | 표준화한 원 피처(v4 입력 14개) 평균 벡터 ($L_2$ 정규화) |
| 최근접 이웃 검색 | `sklearn.NearestNeighbors` 코사인 유사도 정확 kNN 상위 10개 추출 $\rightarrow$ `web/public/data/{season}/similar.json` 저장 |
| 정량 평가 4종 | ① 이웃 일관성(이웃 10개 평균 whiff%·xwOBAcon과 자기 값의 Spearman $\rho$), ② 구종 순도(이웃 중 동일 구종 비율), ③ 연도 안정성(2025$\rightarrow$2026 이웃 중복률), ④ 대표 구종(스위퍼·스플리터 5개) 정성 점검 |
| 배포 결정 로직 | 임베딩의 이웃 일관성 $\rho$가 원 피처 기준선 이상이면 임베딩 채택, 미달 시 원 피처 기준선으로 `similar.json`을 생성하되 비교 실험 결과를 `/model` 페이지에 그대로 공개 |
| 웹 UI 연결 | 투수 페이지 구종 표 아래 '유사 구종' 패널 추가(구종 선택 시 유사 투수·구종 10개, 유사도, 구위, 링크 표시 및 `'모델이 보는 유사성'` 정의 명시) |

### 3.2 검증 및 완료 기준
- [ ] 임베딩 vs 원 피처 기준선 4종 평가 지표를 산출하고 `/model` 페이지 및 문서에 기록.
- [ ] `daily` 워크플로에 `similar.json` 갱신 단계 연결.

---

## 4. [기능 ④] 무과금($0) LLM 스카우팅 리포트 배치 파이프라인

클라이언트 API 호출 없이 파이프라인에서 주 1회 정적 리포트 JSON을 생성합니다. **비용이 $0이 되도록 결제 수단 미등록 상태의 무료 클라우드 API 풀(Google Gemini + Groq Cloud)을 결합**하여 구현합니다.

### 4.1 무료 할당량 극대화 아키텍처 (핵심 설계)
1. **멀티 프로바이더 + 멀티 모델 자동 폴백 풀 (Free Pool Rotation)**:
   - 무료 API는 **모델 ID 단위로 일일 요청(RPD)과 일일 토큰(TPD) 한도가 독립 부여**됩니다.
   - 특정 모델에서 `HTTP 429` 발생 시 응답 헤더/메시지를 분석하여 **분당 제한(RPM/TPM)**이면 짧은 대기(`retry-after`) 후 재시도하고, **일일 쿼터 소진(RPD/TPD)**이면 해당 모델을 `exhausted_models` 집합에 넣고 즉시 다음 무료 모델로 폴백합니다.
   - **우선순위 모델 풀 구성**:
     1. `gemini`: `gemini-3.8-flash` (주력 고품질, 무료 티어 Context Caching 활용 가능)
     2. `gemini`: `gemini-3.6-flash` (1차 폴백, 별도 쿼터 버킷)
     3. `groq`: `openai/gpt-oss-120b` (30 RPM / 1,000 RPD / 200K TPD)
     4. `groq`: `qwen/qwen3-32b` (60 RPM / 1,000 RPD / 500K TPD)
     5. `groq`: `meta-llama/llama-4-scout-17b-16e-instruct` (30 RPM / 1,000 RPD / 500K TPD)
     6. `gemini`: `gemini-3.5-flash-lite` (대량 처리 폴백)
     7. `gemini`: `gemma-4-31b-it` (오픈웨이트 별도 버킷 폴백)
2. **다중 투수 마이크로 배칭 (Multi-Pitcher Micro-Batching)**:
   - 투수 1명당 1회 호출하지 않고, **1회 API 호출에 투수 3~4명의 `facts` 데이터를 배열로 묶어 전송**합니다.
   - 이를 통해 전체 요청 횟수(RPD)를 75% 절감하고, 시스템 프롬프트 중복 전송을 줄여 입력 토큰을 40~50% 절약합니다.
   - 묶음 응답 수신 후 투수별로 검증기를 실행하고, **검증에 실패한 투수만 단건으로 재생성(최대 2회)**합니다.
3. **한·영 동시 생성 및 JSON 경량화**:
   - 한국어(`ko`)와 영어(`en`)를 단일 JSON 응답 스키마로 한 번에 생성합니다.
   - 입력 `facts` JSON은 공백을 제거(`separators=(',', ':')`)하여 토큰 소모를 최소화합니다.
4. **증분 해시 캐싱 및 체크포인팅 (Checkpointing)**:
   - 투수별 `facts` 객체의 SHA-256 해시를 계산하여 기존 `web/public/data/{season}/reports/{id}.json`에 저장된 `facts_hash`와 일치하면 API 호출을 건너뜁니다.
   - 배치 도중 중단되더라도 재실행 시 이어서 진행할 수 있도록 **마이크로 배치(투수 3~4명) 완료 시마다 즉시 파일로 디스크에 저장**합니다.

### 4.2 `llm_reports.py` 상세 구현 요구사항

```python
# 출력 파일 경로: web/public/data/{season}/reports/{pitcher_id}.json
# 개별 리포트 JSON 스키마:
{
  "pitcher_id": 123456,
  "season": 2026,
  "facts_hash": "sha256_hex_string",
  "model": "gemini-3.8-flash",
  "generated_at": "2026-11-16T00:00:00Z",
  "verified": true,
  "ko": "한국어 스카우팅 리포트 본문...",
  "en": "English scouting report body..."
}
```

- **대상**: 정규시즌 300구 이상 투수.
- **Facts 추출**: `export_web_data.pitcher_payload`, `league_payload`, `official_stats` 결과에서 요약 지표, 구종 표, 퍼센타일, 스카우팅 노트 근거값 및 **지표 방향성 메타데이터(높을수록 좋은 지표 vs 낮을수록 좋은 지표)**를 추출합니다.
- **프롬프트 규칙**:
  - 기존 사이트 문체 규칙(`ko.ts` 상단 주석 기준) 준수, 처방·훈수체 금지.
  - **"입력된 `facts` JSON에 존재하지 않는 숫자나 고유명사(투수명·구종명)는 절대 생성하지 말 것"** 명시.
  - Gemini 호출 시 `response_mime_type="application/json"`, Groq 호출 시 `response_format={"type": "json_object"}` 강제.
- **자동 검증기 (`verify_report`)**:
  1. **숫자 환각 검사**: 생성된 `ko`·`en` 본문에서 정규식으로 모든 숫자를 추출하여 해당 투수의 `facts` 내 숫자 집합과 대조합니다. 표기 차이(`.245` == `0.245`, `38.5%` == `0.385`, 반올림 소수점 첫째 자리 등)를 허용하는 정규화 비교 함수를 작성하고 단위 테스트(`tests/test_report_verifier.py`)를 포함하세요.
  2. **고유명사 및 금지어 검사**: 길이 제한, 금지 표현(처방·훈수체), 허용되지 않은 구종명 포함 여부 확인.
  3. **방향성 모순 검사**: 낮은 수치(예: 하위 퍼센타일 또는 불리한 지표)를 강점으로 서술하거나 그 반대로 서술하는 패턴 검사.
  4. **실패 처리**: 검증 실패 시 해당 투수만 단건으로 최대 2회 재생성하며, 그래도 실패하면 해당 투수의 리포트 JSON을 생성하지 않고(또는 기존 검증 통과본 유지) 로그에 기록합니다.

### 4.3 평가 및 워크플로 (`reports.yml`)
- **고정 샘플 20명 회귀 평가 (`--eval-sample`)**:
  - 투수 20명을 고정 샘플로 지정하여 **Gemini 계열(`gemini-3.8-flash`) vs Groq 계열(`openai/gpt-oss-120b` 또는 `qwen/qwen3-32b`)** 간 첫 생성 검증 통과율, 재생성 횟수, 평균 길이, 소요 토큰을 비교하는 마크다운 리포트(`outputs/reports_eval.md`) 생성 기능을 포함하세요.
- **CLI 옵션 지원**:
  - `python llm_reports.py --season 2026 --batch-size 4 --limit 50` 처럼 배치 크기와 최대 생성 인원을 제어할 수 있는 인자를 제공하세요.
- **GitHub Actions (`reports.yml`)**:
  - 주 1회 스케줄 및 `workflow_dispatch`(수동 실행 시 `limit` 입력 가능) 설정.
  - 필요한 GitHub Secrets: `GEMINI_API_KEY`, `GROQ_API_KEY` (둘 중 하나만 설정되어 있어도 동작하도록 구현).
- **웹 UI 연결**:
  - 투수 상세 페이지 상단에 '스카우팅 리포트' 카드를 추가하고 `'AI 생성 ({model}) · 숫자 검증 통과 · {generated_at}'` 배지를 표시합니다. 리포트 JSON이 없는 투수는 카드를 숨깁니다.

---

## 5. 클로드 코드 실행 절차 (Step-by-Step)

작업을 시작할 때 다음 순서로 진행하세요:

1. **저장소 구조 파악**:
   - 현재 디렉터리의 `stuff_pipeline.py`, `hof_net_r.py`, `export_web_data.py`(또는 대응 모듈), `web/` 내부 컴포넌트 및 `.github/workflows/` 파일 구조를 먼저 스캔하고 요약 보고하세요.
2. **단계별 구현 및 로컬 테스트**:
   - **Step 1**: 기능 ①(`monitor.py`, `retrain_gate.py`, `/model` UI, 워크플로) 구현 및 로컬 검증.
   - **Step 2**: 기능 ②(`export_sim_model.py`, `gbdt.ts`, `sim_parity.mjs`, `/simulator` UI) 구현 및 패리티 오차 검증.
   - **Step 3**: 기능 ③(`pitch_embeddings.py`, 4종 평가, 투수 페이지 유사 구종 UI) 구현 및 기준선 비교 결과 기록.
   - **Step 4**: 기능 ④(`llm_reports.py` 무료 멀티 모델 폴백 라우터 + 마이크로 배칭 + 숫자 검증기 + 단위 테스트, `/pitcher` 리포트 카드 UI, `reports.yml`) 구현 및 20명 샘플 드라이런 검증.
3. **문서화 마무리**:
   - 모든 기능 구현 후 `README.md`와 `/model` 페이지에 아키텍처 다이어그램 및 각 단계의 실측 검증 지표를 업데이트하세요.