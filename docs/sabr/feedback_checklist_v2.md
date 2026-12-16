# SABR 원고 v2 : 피드백 반영 대조표

- 피드백 : ChatGPT 검토 (2026-12-16). 체크리스트는 15항목(P0 6 · P1 5 · P2 4)이고, 4.7 불일치 표 5행과 5 · 6 · 7절 제안이 따로 있다.
- 원고 : `/research` 영어판(제출본) 절 번호. 한국어판도 같은 구성이다. 수치 출처는 `docs/sabr/sources_v2.md` 에 있다.
- 상태 : ✅ 반영 · ⚠️ 반영했지만 결과가 약함(원고에 그대로 적음) · ❌ 못 함(원고 한계에 적음)
- 12/17 추가 : 사용자 결정으로 자체 모델 비교는 LightGBM 만 쓴다(HOF-Net-R 을 표 · 본문에서 뺌). 사용자가 내려받아 준 FanGraphs 자료로 P2-1 을 반영했다.

## P0 · 반드시 수정 (6)
| # | 피드백 | 조치 | 원고 위치 | 상태 |
|---|---|---|---|---|
| P0-1 | Whiff head 의 실제 조건부 확률 정의 (4.1) | π = P(W \| W∪B) 로 정의했다. 피드백 권장 문장 "The whiff head estimates … Foul balls and takes are excluded from the training target."을 그대로 썼다. 헤드 평균 π̂ .396 vs 실제 W/(W+B) .385 vs 일반 whiff% W/Swing .228 을 나란히 적었다 | 4절 CHIN 설명 · 수량 표, 5절 헤드 점검 | ✅ |
| P0-2 | 2024→2025 는 소급 분석으로 표기 (4.4) | 표 열을 forward(2025→26, 1,113개)와 retro(2024→25, 1,094개)로 나눴다. 주 근거는 forward 다. forward 에서 CHIN 다음 시즌 whiff% ρ .807 은 직전 whiff% 자신 .811 과 비슷하다는 점도 적었다. 개발 중 2026 결과를 본 이력(E19 vs E20-F 선택)도 밝혔다 | 3절 데이터, 5절 안정성 표 · 본문 | ✅ |
| P0-3 | PitchingBot 등 기존 연구와의 차별성 (4.3) | 선행 연구로 PitchingBot(Grove), FanGraphs "Spiciest Meatballs"(Clemens 2024), Stuff+ primer, tjStuff+ 를 적었다. 결과를 나눠 보는 것 자체는 새롭지 않다고 밝혔다. 새로운 점은 세 가지의 결합이다 : 명시적 2 · 3차 상호작용, 헛스윙 · 타구 이중 헤드, 경로 · 변수 · 조합 단위의 정확한 가법 분해. TreeSHAP 은 정확한 Shapley 값을 계산할 수 있다고 쓰고, CHIN 의 장점은 설명이 함수 구조와 바로 이어지는 데 있다고 고쳤다 | 2절 질문, 참고문헌 | ✅ |
| P0-4 | VAA 보정의 로케이션 설명 (4.5) | "adjusted for plate-crossing height"로 고쳤다. plate_z 는 보정에만 쓰고 모델 입력에는 없다고 밝혔다. 2026 좌표 변경은 민감도 분석(P2-2) 결과와 함께 한계에 적었다 | 4절, 10절 한계 | ✅ |
| P0-5 | 5구 안정화는 외삽 추정 (4.6) | 피드백 권장 문장 "A reliability model fitted to the split-half correlations suggests …"를 썼다. K = 3.9구(구위)와 78스윙(whiff%)은 단위가 다르다고 밝혔다. 실측 곡선(P2-3)도 넣었다 | 5절 안정화 | ✅ |
| P0-6 | 타구 가치와 학습 표본 정의 (4.7) | 타구 가치는 순서형(아웃 0 · 단타 1 · 2/3루타 2 · 홈런 3) 기댓값을 Gamma→Beta 로 0~1 score 에 매핑한 값이고 기대 루타가 아니라고 썼다. contact head 는 그 score 를 예측한다. 모든 수치를 eligible 투구 한 표본으로 다시 계산했다 | 3절, 4절 | ✅ |

## P1 · 수상 경쟁력 강화 (5)
| # | 피드백 | 조치 | 원고 위치 | 상태 |
|---|---|---|---|---|
| P1-1 | 구종 내 경로별 상관 (6-A) | 구종 평균을 뺀 Spearman ρ 와 투수 군집 bootstrap 1,000회 95% 구간을 전체 ρ 옆에 뒀다. 헛스윙 경로 ~ whiff% : 전체 .86 → 구종 안 .55 [.48, .61]. 타구 경로 ~ xwOBAcon : −.34 → −.21 [−.29, −.12]. 구종별 ρ 도 넣었다(스위퍼 −.42, 싱커 −.36, 커브 .01) | 5절 경로 타당성 표 | ✅ (타구 경로는 ⚠️ : 구종 안에서 약함, 원고에 적음) |
| P1-2 | 비슷한 구위 두 공 심층 비교 (5.1) | Meyer 스위퍼 69.5 vs Bassitt 커브 68.9 로 글을 시작한다. 경로 막대 그림, 실제 결과 표(Whiff% · CSW · xwOBAcon · Barrel% · GB% · EV/LA · BIP), 같은 스위퍼 쌍 4개, 요인 묶음별 기여, 물리량, 가장 큰 조합 효과를 넣었다 | 1절, 7절 | ✅ |
| P1-3 | 싱커 · 커브 반례 분석 (5.2 · 5.3) | 8절 "Are sinkers bad pitches, or is our definition of stuff biased toward missing bats?" : 자기 타깃 대비 편향(싱커 +4.0점 낮게 봄), 파울 42%, 스윙 100번당 run value(싱커 2.50 > 포심 2.22 · 커브 2.28), 싱커 안 상관, 타구 억제가 좋은 싱커 6개. 평균만 보고 편향이라고 단정하지 않았다. 9절 반례 : Liberatore 커브 등 7개, 잡음 몫 88%, 로케이션 설명력 0.6%, \|z\|>1.96 비율 7.6% | 8절, 9절 | ✅ |
| P1-4 | 두 헤드 원출력 검증 (4.2) | π̂ · μ̂ 와 D_W · D_C 를 구분한 표를 넣었다. D_C 에 π 가 들어간다는 점, 분해가 유일하지 않고 인과도 아니라는 점(기준 표본 · 배분 규칙 의존)을 적었다. 헤드 보정(평균, 십분위)과 경로 타당성 표에 π̂ · μ̂ 행을 넣었다 | 4절 수식 · 수량 표 · 주의, 5절 | ✅ |
| P1-5 | 경로 2차원 산점도 | 655개 투수×구종 산점도를 넣었다. 같은 총점 대각선, 사례 강조, 마우스 · 터치 값 표시, 전체 표 보기를 넣었다 | 6절 | ✅ |

## P2 · 여유가 있다면 (4)
| # | 피드백 | 조치 | 원고 위치 | 상태 |
|---|---|---|---|---|
| P2-1 | FanGraphs Stuff+ · PitchingBot 비교 (6-C) | 자동 수집은 막혔고(Cloudflare 403), 사용자가 2026 리더보드를 직접 내려받아 줬다. 1,758개 투수×구종을 이름으로 붙였다. 구종 안 whiff% ρ : CHIN .447 > Stuff+ .398 > PitchingBot .327 (CHIN − Stuff+ +.049 [.012, .086]). 타구 xwOBA · run value 는 Stuff+ 가 낫다(−.173 vs −.112, .248 vs .210). Stuff+ 를 고정해도 헛스윙 경로 부분 ρ .31 [.26, .35]. 같은 구종 · 같은 Stuff+ 5분위 안에서 헛스윙 경로 상위 절반의 whiff% +3.0%p [2.4, 3.6]. 타구 경로는 Stuff+ 에 거의 더하지 않음(−.05 [−.11, .00]). 피드백이 말한 "가장 설득력 있는 결과"(Stuff+ 가 비슷한 공을 두 헤드가 구별)를 헛스윙 쪽에서 확인했다. **v2.1 (12/17 저녁)** : 피드백 6-C 표의 Whiff Head · Contact Head 행을 추가했다(π̂ whiff% .450, μ̂ xc +.109 타자 기준). Stuff+ 가 같은 쌍 표를 넣었다(2,027쌍, whiff 쪽 일치 55%, 타구 쪽 50% 를 함께 밝힘). Meyer–Bassitt 를 Stuff+ 와 PitchingBot 이 반대로 매긴다(Stuff+ 백분위 31 대 79, PitchingBot 90 대 52). 싱커의 구종 간 위치는 CHIN 12 · whiff% 15 인데 Stuff+ 50 · run value 48 이다(8절 표). 반례 두 공의 외부 점수도 적었다 | 5절 "Against public stuff grades" · "Same Stuff+, different paths", 8절 구종 간 위치 표, 9절 반례, 머리 핵심 결과, 10절 한계 | ✅ (타구 쪽 ⚠️) |
| P2-2 | 2026 Statcast 측정 기준 민감도 (4.5) | 2026 좌표를 궤적으로 앞면 기준으로 바꿔 HAVAA 와 waste 를 다시 계산했다(재학습 없음). 점수 변화 평균 −0.24 (SD 0.44), 투구 r .999, whiff% ρ .789 → .784, xwOBAcon ρ −.154 → −.154. 구종별 변화(커브 +0.82 등)와 waste 집합 변화(13,773구)도 적었다. ABS 고정 존은 되돌릴 수 없다는 점도 적었다 | 10절 한계 | ✅ |
| P2-3 | 실제 소표본 반복 추출 안정화 곡선 | n = 5 · 10 · 20 · 50 · 100 의 서로 겹치지 않는 두 표본, 구종 평균 제거, 200회 반복. 구위 r .82(5구) → .99(100구), whiff% .08(5스윙) → .62(100스윙). 모형 값과 함께 표로도 볼 수 있다 | 5절 그림 | ✅ |
| P2-4 | 검증 CSV · 고정 모델 버전 · Git commit 공개 | 모델 이름, checkpoint sha16 `11873ec4e7954c8a`, seed 42, v2 스크립트와 `outputs/sabr_v2` CSV 링크, 원본(v1) 링크를 넣었다. 버전 고정은 태그로 한다 : 현재 공개판 `sabr-manuscript-v2.2`, 이전 `sabr-manuscript-v2.1` · `sabr-manuscript-v2` · `sabr-manuscript-v1` (모두 push 완료) | 11절 재현 | ✅ |

## 4.7 작은 불일치 (5)
| 원고 v1 표현 | v2 | 위치 |
|---|---|---|
| Expected bases | 순서형 타구 가치 score 로 정의하고 "not expected bases"라고 밝혔다 | 4절 |
| 50 is a league-average pitch | "50 = 2025 학습 분포 중앙값"으로 고쳤다. 사이트의 홈 문구와 점수 근거 설명도 같이 고쳤다 | 4절, 홈, /explain |
| 100+ pitches (그룹 크기는 전체 행, 점수는 waste 제외) | 그룹 크기, 점수, 결과를 모두 eligible 투구로 다시 계산했다. v1 → v2 차이는 `sources_v2.md` 2절에 있다 | 3절 |
| Contact head predicts how hard the ball is hit | "expected batted-ball value score, given a ball in play"로 고쳤다 | 4절 |
| Every pitch thrown since 2024 | "graded pitches (waste pitches excluded)"로 고쳤다(사이트 description, 홈 문구) | layout description, 홈 |

## 그 밖의 제안
| 피드백 | 조치 | 위치 | 상태 |
|---|---|---|---|
| 5절 : 표를 저자가 해석하라 | 리더보드 뒤에 해석 문단을 넣었다. 각 표 · 그림 아래에 읽는 법 설명을 붙였다 | 6절 등 | ✅ |
| 6-B : 같은 총점, 다른 경로 (시간 외 검증) | 2025 로 적합하고 2026 에서 시험했다. R = D_W − D_C 10점당 2026 whiff% +2.1%p [1.0, 3.3]. 다만 표본 밖 R² 개선은 +.001 [−.004, .007]로 작다. xwOBAcon 은 개선이 없다. 쌍 388개에서 헛스윙 쪽이 whiff% 가 더 높은 비율은 58% [48, 70]. 이것을 그대로 적었다 | 1절(쌍), 6절 그림 · 본문 | ⚠️ (whiff 효과는 있음, 설명력 증가는 작음) |
| 7절 : 제목 · 구성 변경 | 제목 "Two Ways to Win: What a Single Stuff Grade Hides". 부제는 추천 문장을 다듬어 썼다. 구성은 사례 → 질문 → 데이터 → 방법 → 검증 → 발견 → 물리 → 싱커 → 반례 → 한계 → 재현 순서다 | 머리, 목차 | ✅ |
| 8절 : 공개일 확인, 제출 URL | 공개 2026-12-16 · 개정 2026-12-17 로 적고 개정 안내를 넣었다. 메일 초안의 URL 은 쿼리 없는 https://stuff-lab.vercel.app/research 다 | 머리, 기획서 부록 A | ✅ |
