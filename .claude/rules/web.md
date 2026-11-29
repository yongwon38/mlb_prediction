---
paths:
  - "web/**"
  - "export_web_data.py"
  - "export_sim_starts.py"
  - "export_similar.py"
  - "export_sim_model.py"
---

# 웹·export 규칙

## export 스크립트 (실행 순서대로)
```
export_web_data.py     웹용 데이터 export (시즌별 구위 score -> web/public/data/{season}/ : index·league·summary·stats(MLB 공식 기록).json, p/ e/ 투수별 .json.gz(경기·타석 표 포함))
export_sim_starts.py   구위 시뮬레이터 시작점 -> web/public/data/{season}/sim_starts.json (리그 구종별 입력 중앙값·1/99 분위, 투수×구종 정규시즌 100구+ 평균 입력). export_web_data 다음에 실행 (시즌 폴더를 비우므로)
export_similar.py      유사 투구 검색 인덱스 -> web/public/data/{season}/similar.json (투수×구종 정규 100구+ : HOF ZIB 은닉 64 평균 float16 + 입력 14 평균, 검색은 브라우저 web/lib/similar.ts). export_sim_starts 다음에 실행. 평가 : experiments/similar_eval.py -> outputs/similar/
export_sim_model.py    구위 시뮬레이터 모델 -> web/public/sim/hof_r.json (시드 42 HOF 가중치·전처리·스케일러 표, git 커밋) + 패리티 고정 세트 web/scripts/fixtures/sim_parity.json. 모델이 바뀔 때만 실행. 검증 : web 에서 node scripts/sim_parity.mjs
```
- `export_web_data.py`·`export_sim_starts.py`·`export_similar.py` 는 `ops.py` 의 `WEB_CODE` 에 들어 있어, 고치면 web_id 가 바뀌고 배포 때 전 시즌 웹 데이터가 다시 생성된다 (몇 시간). 새 산출물은 가능하면 별도 스크립트로 둔다
- `web/public/data/` 는 커밋하지 않는다. 웹 데이터 갱신은 `git push` 하면 자동 (`.claude/rules/cloud-ops.md`)

## 웹 앱
- `web/` : Next.js 분석 페이지 (static export, Vercel 배포) : / 홈, /pitcher, /games, /explain(/pitch-types, /bands, /pitch), /simulator, /similar
- 서버 코드 없음 (`output: "export"`). 데이터는 `public/data` 의 JSON 을 클라이언트에서 fetch
- 웹 표시는 전체 경기 유형(`load_season`) : 같은 모델로 점수를 매기고 `gt`(0 정규 / 1 포스트 / 2 시범)로 구분. 비정규 투구의 '주 패스트볼 대비 차이'는 그 투수의 정규시즌 주 패스트볼 기준
- 좌투수의 좌우 성분(수평 무브먼트, 릴리스 좌우, 회전축, 패스트볼 대비 수평 차)은 우투 기준으로 반전된 값이다 (시뮬레이터 입력도 같은 좌표)
- 문체 규칙(처방·훈수체·명령형 금지)은 `web/lib/i18n/ko.ts` 상단 주석을 따른다. ko/en 문구는 기존 사전에 추가

## 대체 모델 (HOF)
- `export_web_data.ALT_MODELS = {'hof': 'hof_r'}`. 같은 투수 파일에 접미사 필드(p/ `sh`, 경기·타석 `sh/sh60/shmax`, e/ `h0..h7`)로, 집계는 `index.hof.json`·`league.hof.json`·`summary.hof.json` 으로 저장
- 웹 기본 표시는 hof, LGBM 은 URL `model=lgbm` (`web/lib/model.ts` : UI 기본 `DEFAULT_MODEL` 과 파일 접미사 기준 `DATA_BASE_MODEL = "lgbm"` 은 별개. LGBM 복귀 = `DEFAULT_MODEL = "lgbm"`, `SHOW_MODEL_PICKER = true`)

## 확인
- `tsc --noEmit`, `eslint` 통과. 화면 변경은 로컬 dev 서버에서 데스크톱과 모바일(390px) 모두 확인
