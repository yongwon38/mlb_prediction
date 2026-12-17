// 화면 문구 (한국어). 영어 사전(en.ts)은 이 객체와 같은 모양이어야 한다 (Dict 타입)
// 문체 : 제목은 야구팬이 바로 아는 말(내부 모델 용어 금지). 부제는 "무엇을 보여 주는지"를 한 문장 평서문(…다)으로.
// 모델·계산 용어(doc2vec, 코사인, 퍼플렉시티, Shapley 등)는 "계산 방법"·"읽는 법" 같은 접기 영역에만 둔다.
// 명령형("…하세요"), 훈수("…해야 합니다"), 슬로건, "~음/~함" 전보체, "·" 로 이어 붙인 나열은 쓰지 않는다.
// 영어 · 숫자 · 괄호 뒤 조사는 붙여 쓴다 ("CHIN은", "2025년으로"). 숫자 바로 뒤에는 받침에 따라 바뀌지 않는 조사(에 · 까지 · 만큼 · 보다)나 단위(점 · 구 · 개)를 쓴다.
// 연구 글 용어 : eligible → 채점 투구, run value → 런 밸류, bootstrap → 부트스트랩, 기울기 R → 쏠림.
// 부제가 필요 없으면 "" (Section·EmptyState 는 빈 문자열이면 그리지 않음)
import type { Research } from "../research";
import { r3, r2, sg, p1, p0, ci, s3 } from "../researchFmt";
/** 비율 -> 백분위 정수 : 0.499 -> "50" */
const pK = (v: number) => String(Math.round(v * 100));

const n = (x: number) => x.toLocaleString("ko-KR");
const ymd = (d: string) => d.split("-").map(Number);
const fmtKoDate = (d: string) => (([y, m, dd]) => `${y}년 ${m}월 ${dd}일`)(ymd(d));
const EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const fmtEnDate = (d: string) => (([y, m, dd]) => `${EN_MONTHS[m - 1]} ${dd}, ${y}`)(ymd(d));

export const ko = {
  meta: {
    title: "Stuff Lab · MLB 구위 지표",
  },
  langName: "한국어",
  langAria: "언어",
  theme: { aria: "테마", system: "시스템", light: "라이트", dark: "다크" } as Record<string, string>,
  model: {
    aria: "구위 모델",
    names: { lgbm: "LGBM", hof: "HOF-Net", chin: "CHIN" } as Record<string, string>,
    titles: { lgbm: "LightGBM v4", hof: "HOF-Net-R (신경망)", chin: "CHIN E20-F (기본, 해석형 신경망)" } as Record<string, string>,
    notice:
      "신경망 모델(HOF-Net-R)로 매긴 점수다. 공 하나하나의 예측 정확도는 기본 모델과 비슷하고, 구위 순위가 헛스윙률과 맞아떨어지는 정도는 조금 낮다.",
  },

  nav: { home: "홈", pitcher: "투수", games: "경기", explain: "점수 근거", simulator: "시뮬레이터", similar: "비슷한 공", pattern: "볼배합", research: "연구" },
  footer: { credit: "데이터 출처 Baseball Savant (Statcast). 선수 사진과 구단 로고의 저작권은 MLB에 있으며, MLB와 관계없는 개인 분석 사이트다." },

  // /research : SABR 출품 연구 글 v2 (수치는 lib/research.ts, 출처 outputs/sabr_v2)
  research: {
    eyebrow: "연구",
    title: "같은 구위, 다른 승부 : 구위 점수 하나가 감추는 것",
    dek: "구위 점수가 같은 두 공도 이기는 방식은 전혀 다를 수 있다. 해석형 투구 모델 CHIN으로 공마다 헛스윙을 얼마나 끌어내는지, 맞았을 때 피해를 얼마나 줄이는지 나눠 보고, 지금의 구위 정의가 어디서 어긋나는지도 살펴본다.",
    author: "최용원 (Yongwon Choi)",
    published: (d: string) => `${fmtKoDate(d)} 공개`,
    revised: (d: string) => `${fmtKoDate(d)} 개정`,
    launched: (d: string) => `Stuff Lab은 ${fmtKoDate(d)}부터 운영 중`,
    tocTitle: "목차",
    keyTitle: "핵심 결과",
    key: (r: Research) => [
      `CHIN의 구위 점수는 대부분 헛스윙 점수다. 2026년 채점 투구가 300구 이상인 투수별 구종 ${n(r.groups2026.g300)}개를 보면 헛스윙 경로가 타구 경로보다 4배쯤 넓게 퍼져 있다(표준편차 ${r.pathSize.groupSdW.toFixed(1)}점 대 ${r.pathSize.groupSdC.toFixed(1)}점). 구위 점수가 무엇에 점수를 주는지는 모델을 어떻게 만들었는지에 따라 달라진다. 런 밸류에 맞춘 Stuff+는 구종 순위를 다르게 매긴다(8절).`,
      `점수가 같아도 구성에 따라 헛스윙률이 달랐다. 점수와 구종을 고정하고 헛스윙 경로 쪽으로 10점 쏠릴 때마다 2026년 헛스윙률이 ${r.sameGrade.whiff.coef26[0] >= 0 ? "+" : ""}${p1(r.sameGrade.whiff.coef26[0])}%p 높았다(95% 구간 ${ci(r.sameGrade.whiff.coef26, p1, " ~ ")}). 다만 2025년 데이터로 적합한 모델에서 표본 밖 예측력이 늘어난 폭은 작았고, 통계적으로 확실하다고 할 수 없다(R² ${((w) => `${w.dR2[0] >= 0 ? "+" : "−"}${Math.abs(w.dR2[0]).toFixed(4)}, 구간 ${w.dR2[1].toFixed(4)} ~ ${w.dR2[2].toFixed(4)}`)(r.sameGrade.whiff)}). 타구 xwOBA는 한 시즌 타구 결과의 변동이 너무 커서 같은 결론을 내리지 못했다.`,
      `타구 점수는 안정적이지만 타구 결과는 그렇지 않다. 같은 공의 타구 경로는 2025년에서 2026년으로 꾸준히 이어졌지만(r ${r2(r.nextSeason.yoy.c)}) 타구 xwOBA는 r ${r2(r.nextSeason.yoy.xc)}에 그쳤다. 다음 시즌 타구 xwOBA 순위는 직전 시즌 xwOBA보다 타구 경로가 조금 더 잘 맞혔다(|ρ| ${r2(-r.nextSeason.contact.pooled.c[0])} 대 ${r2(r.nextSeason.contact.pooled.self[0])}). 다만 같은 구종 안에서는 두 값의 차이를 가릴 수 없다. 점수가 안정적이라고 해서 능력까지 안정적이라는 증거가 되지는 않는다. 모델이 매번 같은 방향으로 틀릴 수도 있기 때문이다.`,
      `싱커는 평균 ${r.pitchTypes.find((x) => x.pt === "SI")!.stuff.toFixed(1)}점으로 가장 낮은데, 여기에는 여러 이유가 겹쳐 있다. 싱커는 헛스윙을 적게 끌어내고, 학습 타깃은 파울을 세지 않는다(싱커 상대 스윙의 ${p0(r.swingRV.SI.share.foul)}%가 파울인데, 포심은 ${p0(r.swingRV.FF.share.foul)}%로 더 많다). 스윙 결과를 모두 런 밸류로 따지면 싱커는 스윙 100번당 ${r.pitchTypes.find((x) => x.pt === "SI")!.rvSw.toFixed(2)}점을 막아 포심(${r.pitchTypes.find((x) => x.pt === "FF")!.rvSw.toFixed(2)})이나 커브(${r.pitchTypes.find((x) => x.pt === "CU")!.rvSw.toFixed(2)})보다 많다. 모델 자체도 자기 타깃과 비교해 싱커를 약 ${r.pitchTypes.find((x) => x.pt === "SI")!.bias.toFixed(1)}점 낮게, 커브를 ${Math.abs(r.pitchTypes.find((x) => x.pt === "CU")!.bias).toFixed(1)}점 높게 매긴다. 런 밸류를 기준으로 하면 순위가 달라진다. 런 밸류에 맞춰 학습한 Stuff+는 평균 싱커를 전체 공 가운데 백분위 ${pK(r.benchmark.byType.find((x) => x.pt === "SI")!.sp[0])}에 두지만, CHIN은 ${pK(r.benchmark.byType.find((x) => x.pt === "SI")!.chin[0])}에 둔다. 점수가 낮은 것은 타깃이 무엇에 점수를 주는지와 CHIN의 보정 오차가 함께 반영된 결과일 뿐, 싱커에 야구적 가치가 없다는 뜻은 아니다.`,
      `점수 자체는 검증을 통과하고, 공개 구위 점수에 없는 정보도 담고 있다. 학습에 쓰지 않은 2026년 시즌에서 CHIN의 투수별 구종 평균 점수는 같은 타깃으로 학습한 LightGBM보다 헛스윙률 순위를 잘 맞힌다(ρ ${r3(r.validity.y2026.chin.whiff)} 대 ${r3(r.validity.y2026.lgbm.whiff)}). 같은 구종 안에서는 FanGraphs Stuff+보다도 낫고(${r3(r.benchmark.within.chin[0][0])} 대 ${r3(r.benchmark.within.stuffPlus[0][0])}), Stuff+가 비슷한 공끼리 비교해도 헛스윙 경로가 큰 쪽 절반의 헛스윙률이 ${(r.benchmark.bins.stuffPlus.whiff[0] * 100).toFixed(1)}%p 높다. 타구 질은 런 밸류에 맞춰 만든 Stuff+가 더 잘 맞힌다. 런 밸류 자체는 두 점수가 뚜렷하게 갈리지 않는다(차이 ${s3(r.benchmark.deltaWithin.stuffPlus[2][0])}, 95% 구간 ${ci(r.benchmark.deltaWithin.stuffPlus[2], r3, " ~ ")}). 2025년 점수로 2026년을 맞히는 전향 시험에서 CHIN의 예측력은 헛스윙률 자체와 비슷하다(${r3(r.predictive.forward.chin)} 대 ${r3(r.predictive.forward.whiff)}).`,
    ],

    // 1. 같은 점수, 다른 두 공
    s1Title: "같은 점수, 다른 두 공",
    s1a: (r: Research) => {
      const m = r.cases.meyer, b = r.cases.bassitt;
      return [
        `맥스 마이어의 스위퍼와 크리스 배싯의 커브는 2026 시즌을 거의 같은 구위 점수로 마쳤다. 20~80 스카우팅 척도로 각각 ${m.stuff.toFixed(1)}점과 ${b.stuff.toFixed(1)}점이다. 그런데 그 점수에 이른 길은 정반대다. 모델은 마이어의 스위퍼에 헛스윙 경로로 ${sg(m.w)}점, 타구 경로로 ${sg(m.c)}점을 주고, 배싯의 커브에는 ${sg(b.w)}점과 ${sg(b.c)}점을 준다.`,
        `실제 결과도 그 구성대로 나왔다. 마이어의 스위퍼는 스윙의 ${p1(m.whiff)}%를 헛스윙으로 만들었고 배싯의 커브는 ${p1(b.whiff)}%였다. 맞은 타구는 배싯 쪽이 더 약했다. 타구 xwOBA가 배싯의 커브는 ${r3(b.xc)}, 마이어의 스위퍼는 ${r3(m.xc)}이고, 배럴 비율은 배싯 쪽이 절반 수준이다(${p1(b.barrel)}% 대 ${p1(m.barrel)}%). 다만 두 공 모두 표본이 작아서 인플레이 타구가 ${m.bip}개와 ${b.bip}개뿐이다.`,
      ];
    },
    pairLegend: ["헛스윙 경로", "타구 경로"] as [string, string],
    pairAria: "마이어 스위퍼와 배싯 커브의 헛스윙 경로와 타구 경로 (점수)",
    pairSub: (pt: string, g: number) => `${pt} · 구위 ${g.toFixed(1)}`,
    pairCaption: (r: Research) =>
      `2026 정규시즌. 막대는 기준 점수 ${r.baseGrade.toFixed(1)}점에서 두 경로가 더하거나 뺀 점수다. 두 공의 총점 차이는 ${(r.cases.meyer.stuff - r.cases.bassitt.stuff).toFixed(1)}점이다.`,
    caseHead: ["", "마이어 · 스위퍼", "배싯 · 커브"],
    caseRows: ["구위 점수", "헛스윙 경로", "타구 경로", "헛스윙 헤드 π̂", "타구 헤드 μ̂", "헛스윙률", "CSW%", "타구 xwOBA", "배럴 비율", "땅볼 비율", "평균 타구 속도 (mph)", "평균 발사각 (°)", "인플레이 타구", "채점 투구"],
    caseCaption: (r: Research) =>
      `2026 정규시즌, 채점 투구 기준. 경로 값은 기준 점수 ${r.baseGrade.toFixed(1)}점에서 더하거나 뺀 점수다. π̂와 μ̂는 두 헤드의 출력값을 그 공의 채점 투구 전체에서 평균한 값이다. CSW%는 전체 투구 가운데 루킹 스트라이크와 헛스윙의 비율이다. 데이터 : Baseball Savant.`,
    s1b: "커브와 스위퍼는 구종이 다르니, 같은 구종 안에서도 짝을 찾아봤다. 2026 시즌 300구 이상 던진 스위퍼 가운데 점수 차이가 0.5점이 안 되면서 경로 구성은 가장 다른 쌍들이다.",
    sweeperHead: ["스위퍼", "구위", "헛스윙 경로", "타구 경로", "헛스윙률", "타구 xwOBA", "BIP"],
    sweeperCaption: "쌍마다 위 줄이 헛스윙형, 아래 줄이 타구 억제형이다. 네 쌍 모두 타구 억제형 스위퍼의 타구 xwOBA가 낮았고, 헛스윙형 스위퍼의 헛스윙률이 높았던 쌍은 넷 중 둘이다. BIP는 xwOBA가 있는 인플레이 타구 수다.",
    s1c: (r: Research) => {
      const p = r.sameGrade.pairs;
      return `네 쌍만으로는 아무것도 증명하지 못한다. 2026 시즌 100구 이상 던진 투수별 구종 가운데 점수 차이가 1점 이내이고 쏠림 차이가 10점 이상인 쌍 ${n(p.n)}개를 모두 보면, 헛스윙형 공의 헛스윙률이 더 높았던 경우가 ${p0(p.whiff[0])}%(95% 구간 ${p0(p.whiff[1])}~${p0(p.whiff[2])}%)다. 타구 억제형 공의 타구 xwOBA가 더 낮았던 경우는 ${p0(p.xc[0])}%(${p0(p.xc[1])}~${p0(p.xc[2])}%)로 반반 수준이다. 정식 시험은 6절에서 한다. 요약하면 점수가 같을 때 경로 구성은 헛스윙률과 관련이 있지만, 한 시즌 타구만으로는 타구 질에 대해 같은 결론을 낼 수 없다.`;
    },

    // 2. 구위 점수 하나가 감추는 것
    s2Title: "구위 점수 하나가 감추는 것",
    s2: [
      "구위 모델은 구속, 무브먼트, 릴리스, 익스텐션, 회전처럼 공의 물리량만 보고 점수를 매긴다. 코스, 카운트, 타자는 일부러 뺀다. 공을 어떻게 썼는지보다 공 자체를 평가하려는 것이다. [Stuff+](https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/)와 [tjStuff+](https://medium.com/@thomasjamesnestico/modelling-tjstuff-v3-0-10b48294c7fb)가 잘 알려진 공개 사례이고, Stuff Lab도 같은 정의를 따른다.",
      "투구 가치를 결과별로 나누는 시도는 전에도 있었다. Cameron Grove가 만든 [PitchingBot](https://library.fangraphs.com/pitching/pitchingbot-pitch-modeling-primer/)은 사건마다 확률을 예측하는 작은 하위 모델 여러 개를 합친 모델이고, FanGraphs는 그 하위 모델로 [홈런 위험이 큰 공](https://blogs.fangraphs.com/the-spiciest-meatballs-of-2024/)을 분석한 적이 있다. 하지만 대표 점수 하나만 봐서는 어떤 공이 그 점수를 어떻게 얻었는지 알기 어렵다.",
      "이 글은 해석형 신경망 CHIN을 쓴다. 새로운 점은 세 가지를 한데 묶었다는 데 있다. 투구 물리량에 맞춰 고른 명시적인 고차 상호작용 항, 헛스윙과 타구 질을 따로 예측하는 두 출력 헤드, 그리고 모델의 함수 구조에서 곧바로 나오는 가법 분해다. 이 분해로 점수를 경로별(헛스윙 대 타구), 요인별, 요인 조합별로 나눌 수 있다. SHAP 같은 사후 설명 기법은 학습이 끝난 모델을 바깥에서 풀어 설명한다. 트리 모델이라면 TreeSHAP으로 정확한 값을 얻을 수도 있다. CHIN에는 이런 단계가 따로 없다. 점수를 나누는 방식이 모델 수식에 이미 들어 있어서 설명과 예측이 어긋날 일이 없다.",
      "이 글은 네 가지를 묻는다. 두 경로는 구종을 섞었을 때만이 아니라 같은 구종 안에서도 맞는가? 점수가 같아도 경로 구성이 다르면 결과도 다른가? 싱커는 나쁜 공인가, 아니면 지금의 구위 정의가 헛스윙 쪽으로 기울어 있는가? 그리고 모델이 틀릴 때는 왜 틀리는가?",
    ],

    // 3. 데이터와 범위
    s3Title: "데이터와 범위",
    s3: (r: Research) => [
      `Baseball Savant의 투구 단위 Statcast 데이터(pybaseball)에서 정규시즌만 썼다. 아래의 개수, 점수, 결과는 모두 구위 점수가 매겨진 투구(이하 채점 투구)로 계산했다. 존에서 크게 벗어난 공(waste), 몸에 맞는 공, 추적값이 빠진 투구는 점수를 매기지 않는다. 채점 투구는 2024년 ${n(r.pitches.y2024)}구, 2025년 ${n(r.pitches.y2025)}구, 2026년 ${n(r.pitches.y2026)}구다.`,
      "모델은 2025 정규시즌 8월 28일까지의 데이터로 학습하고, 마지막 1개월(8월 29일부터)로 점검했다. 모델 파라미터는 2024년과 2026년 시즌을 본 적이 없다. 분석 단위는 대부분 투수별 구종(투수×구종, Statcast 구종 분류)이고, 한 시즌 채점 투구가 100구 또는 300구 이상인 경우만 쓴다. 헛스윙률은 스윙 가운데 헛스윙의 비율, 타구 xwOBA(xwOBAcon)는 인플레이 타구의 Statcast 기대 wOBA, CSW%는 전체 투구 가운데 루킹 스트라이크와 헛스윙의 비율이다.",
      "2026 시즌은 CHIN 학습에 쓰지 않았지만, 아무도 들여다보지 않은 시즌은 아니다. 지금 사이트에서 돌아가는 버전을 고를 때 2026년 결과를 참고했다. 당시 다른 변형이 2025→2026 헛스윙률 시험에서 조금 더 높았는데(당시 표본 기준 .793 대 .786), 그래도 이 버전을 고른 것은 분해가 정확하고 별도의 '교사' 모델이 필요 없어서다. 따라서 2026년은 모델 파라미터 기준으로는 표본 밖이지만, 모든 설계 선택까지 가린 완전한 블라인드 시험은 아니다.",
    ],

    // 4. CHIN 이 점수를 나누는 방법
    s4Title: "CHIN이 점수를 나누는 방법",
    s4Intro: "점수는 네 단계를 거쳐 나온다.",
    steps: [
      ["타구 가치.", "랜덤 포레스트가 타구 속도, 발사각, 타구 방향, 어택 앵글로 아웃, 1루타, 2·3루타, 홈런 네 가지 결과의 확률을 낸다."],
      ["타깃 점수.", "그 확률을 순서형 값 0 × P(아웃) + 1 × P(1루타) + 2 × P(2·3루타) + 3 × P(홈런)으로 바꾼다. 기대 루타와는 다르다. 2루타와 3루타를 한데 묶었고, 이 척도는 결과의 순서만 나타낸다. 이어서 적합한 Gamma → Beta 보정으로 이 값을 0~1 점수로 옮긴다. 헛스윙은 0점이다. 파울과 지켜본 공(볼, 루킹 스트라이크)은 학습 타깃에 들어가지 않는다."],
      ["구위 모델(CHIN).", "그 점수를 공의 물리량만으로 예측한다. 구속, 무브먼트, 릴리스 위치, 익스텐션, 회전, 팔 각도, 홈플레이트 통과 높이로 보정한 수직 진입각, 주 직구와의 차이를 쓴다. 좌투수는 수평 값의 부호를 뒤집는다."],
      ["20~80 척도.", "예측값은 낮을수록 좋다. 예측을 2025년 학습 분포의 정규 분위수로 바꿔 50 + 10z로 나타낸다. 50은 학습 데이터의 중앙값 투구이고, 10점이 이 척도의 표준편차 1개다."],
    ] as [string, string][],
    chinTitle: "CHIN은 어떻게 생겼나",
    chin: [
      "CHIN(Contextual Higher-order Interaction Network)은 채점표처럼 생겼다. 구속, 수직 무브먼트 같은 요인 묶음마다 학습된 곡선이 하나씩 있고, 요인 2~3개 조합 몇 개는 따로 곡선을 갖는다. 그래서 같은 구속이라도 어떤 무브먼트와 함께 오느냐에 따라 가치가 달라진다는 것을 배울 수 있다.",
      "출력은 두 헤드이고, 각 헤드는 이 곡선들의 합이다. 헛스윙 헤드는 헛스윙이나 채점된 인플레이 타구로 끝난 투구 가운데 헛스윙일 확률을 추정한다. 파울과 지켜본 공은 학습 타깃에서 빠진다. 타구 헤드는 공이 인플레이됐을 때의 기대 타구 가치 점수를 추정한다. 예측은 둘을 이렇게 합친다.",
    ],
    formulaLines: [
      "E[점수 | X] = (1 − π(X)) · μ(X)",
      "헛스윙 경로 D_W = k · ½(μ + μᵣ) · (π − πᵣ)",
      "타구 경로 D_C = −k · (1 − ½(π + πᵣ)) · (μ − μᵣ)",
      "구위 점수 − 기준 점수 = D_W + D_C",
    ],
    formulaNote: (r: Research) =>
      `π = 헛스윙 헤드, μ = 타구 헤드, r = 기준 투구. 분해는 기준 투구 64개와 앙상블 구성원에 대해 평균하고, k는 그 투구의 예측 변화를 점수 변화로 옮기는 비율이다. 두 항을 더하면 기준 투구 대비 예측 변화와 정확히 같다. 점수 단위로 남는 오차는 2026년에 최대 ${r.check.pathSum.toFixed(4)}점이다(기준 점수 바로 근처의 투구만 미분을 쓰기 때문이다). 기준 점수 ${r.baseGrade.toFixed(1)}점은 기준 투구들의 평균 예측을 점수로 바꾼 값이다.`,
    quantHead: ["", "뜻", "척도", "2026 점검"],
    quantRows: (r: Research) => [
      ["π̂ (헛스윙 헤드)", "헛스윙이나 인플레이 타구로 끝났을 때 헛스윙일 확률", "0~1", `평균 ${r3(r.heads.piTarget)}, 실제 ${r3(r.heads.wOverWB)}`],
      ["μ̂ (타구 헤드)", "인플레이됐을 때의 기대 타구 가치 점수", "0~1 (낮을수록 좋음)", `평균 ${r3(r.heads.muBip)}, 실제 ${r3(r.heads.hitBip)}`],
      ["D_W (헛스윙 경로)", "기준 투구와 비교한 π̂의 변화가 점수에 더한 몫", "구위 점수", `투구 단위 표준편차 ${r.pathSize.pitchSdW.toFixed(1)}`],
      ["D_C (타구 경로)", "μ̂의 변화가 점수에 더한 몫. 컨택이 얼마나 자주 일어나는지로 가중된다", "구위 점수", `투구 단위 표준편차 ${r.pathSize.pitchSdC.toFixed(1)}`],
    ],
    quantCaption: (r: Research) =>
      `π̂와 μ̂는 모델이 예측한 값이고, D_W와 D_C는 그 예측이 점수를 얼마나 움직였는지다. D_C 안에는 π̂가 들어 있어서, μ̂가 똑같이 낮아져도 헛스윙이 적은 공일수록 효과가 크다. 표의 π̂·μ̂는 앙상블 구성원의 평균이고 예측은 곱의 평균이므로, (1 − π̂)μ̂와 예측은 2026년에 최대 ${r.check.product.toFixed(4)}만큼 다르다.`,
    cautionTitle: "읽을 때 주의할 점",
    cautions: [
      "경로는 점수에 대한 기여일 뿐, 서로 독립된 능력은 아니다. 타구 경로는 μ̂뿐 아니라 π̂에도 달려 있고, 두 헤드는 입력을 공유한다. 같은 구종 안에서도 타구 경로가 좋은 공은 헛스윙률도 높은 편이다(ρ .33).",
      "분해는 정확하지만 유일하지 않다. 기준 투구와, 곱을 두 항으로 나누는 규칙(여기서는 대칭 규칙)에 따라 값이 달라진다. 헛스윙을 먼저 세는 규칙처럼 다른 규칙을 써도 합은 맞지만 개별 값은 다르다.",
      "이 분해는 모델을 설명할 뿐 인과를 말하지 않는다. 구속 기여가 크다는 것은 모델의 예측이 구속에 따라 크게 움직인다는 뜻이다. 구속을 올리면 헛스윙이 그만큼 늘어난다는 뜻은 아니다.",
    ],

    // 5. 통계적으로 믿을 만한가
    s5Title: "통계적으로 믿을 만한가",
    valIntro:
      "CHIN(사이트 기본 모델)과 LightGBM은 둘 다 Stuff Lab에서 돌아가고 타깃, 입력, 학습 구간, 20~80 척도가 모두 같다. 그러니 두 모델의 차이는 모델 구조에서 온다. 외부 모델(FanGraphs의 Stuff+, PitchingBot)과의 비교는 뒤에서 따로 한다. 첫 시험은 구위 모델이면 으레 거치는 시험이다. 점수가 높은 공일수록 헛스윙이 많고 타구가 약한가?",
    valHead: ["모델", "헛스윙률과의 ρ, 2026", "타구 xwOBA와의 ρ, 2026", "헛스윙률과의 ρ, 2024"],
    models: { chin: "CHIN (기본)", lgbm: "LightGBM" },
    valCaption: (r: Research) =>
      `학습에 쓰지 않은 정규시즌 기준. 2026년은 채점 투구 100구 이상 투수별 구종 ${n(r.validity.groups.y2026)}개, 2024년은 ${n(r.validity.groups.y2024)}개다. 평균 점수와 헛스윙률, 타구 xwOBA(음수가 좋음)의 Spearman 순위 상관이다. 2026년 헛스윙률 ρ는 CHIN이 LightGBM보다 높다(차이 ${s3(r.delta.lgbm[0])}, 95% 구간 ${ci(r.delta.lgbm, r3, " ~ ")}, 투수 단위 부트스트랩 1,000회). 2025년 검증 1개월(${n(r.validity.groups.valid25)}개)에서도 순서가 같다(${r3(r.validity.valid25.chin)} 대 ${r3(r.validity.valid25.lgbm)}). 타구 xwOBA에서는 CHIN이 LightGBM보다 약하다.`,
    benchTitle: "공개 구위 점수와 비교",
    benchIntro: (r: Research) =>
      `FanGraphs는 투수별 구종마다 구위 점수 두 가지를 공개한다. Stuff+와 PitchingBot의 구위 점수다. 2026 정규시즌 값을 내려받아 선수 이름으로 Stuff Lab의 투수별 구종과 연결했다(채점 투구 100구 이상 ${n(r.benchmark.groups)}개, ${p1(r.benchmark.matchShare)}%). FanGraphs는 스위퍼를 슬라이더와 나누지 않으므로 여기서는 한 투수의 슬라이더와 스위퍼를 합쳤다. 두 외부 모델은 CHIN과 달리 런 밸류를 맞히도록 만든 모델이다. 그래서 어느 점수가 가장 좋은지보다, 두 경로가 공개 점수 하나에 없는 정보를 주는지를 본다. 비교는 같은 구종 안에서 한다. Stuff+는 구종 사이의 척도를 런 밸류로 맞추기 때문에, 구종을 섞어 헛스윙률과 상관을 보면 Stuff+가 불리하다(구종을 섞은 헛스윙률 ρ : Stuff+ ${r3(r.benchmark.pooledWhiff.stuffPlus)}, CHIN ${r3(r.benchmark.pooledWhiff.chin)}).`,
    benchHead: ["점수", "헛스윙률과의 ρ", "타구 xwOBA와의 ρ", "런 밸류와의 ρ"],
    benchRows: { stuffPlus: "Stuff+ (FanGraphs)", bot: "PitchingBot 구위 (FanGraphs)", lgbm: "LightGBM (자체)", chin: "CHIN 점수", w: "CHIN 헛스윙 경로", c: "CHIN 타구 경로", pi: "CHIN 헛스윙 헤드 π̂", mu: "CHIN 타구 헤드 μ̂ (클수록 피해 큼)" },
    benchCaption: (r: Research) =>
      `2026 정규시즌, 채점 투구 100구 이상 투수별 구종 ${n(r.benchmark.groups)}개(투수 ${n(r.benchmark.pitchers)}명). 상관은 같은 구종 안의 Spearman ρ로, 구종별 백분위 순위에서 구종 평균을 빼고 계산했다. 95% 구간은 투수 단위 부트스트랩 1,000회로 구했다. 런 밸류는 투수 관점의 100구당 값(클수록 좋음)이고, 타구 xwOBA는 음수가 좋다. Stuff+·PitchingBot : [FanGraphs 리더보드](https://www.fangraphs.com/leaders/major-league), 2026년 12월 17일 내려받음.`,
    benchRead: (r: Research) => {
      const b = r.benchmark, d = b.deltaWithin;
      return `같은 구종 안에서 CHIN은 두 공개 점수보다 헛스윙률 순위를 잘 맞힌다(Stuff+와의 차이 ${s3(d.stuffPlus[0][0])}, 95% 구간 ${ci(d.stuffPlus[0], r3, " ~ ")}, PitchingBot과의 차이 ${s3(d.bot[0][0])}, ${ci(d.bot[0], r3, " ~ ")}). 타구 xwOBA 순위는 Stuff+가 CHIN보다 잘 맞힌다(${r2(b.within.stuffPlus[1][0])} 대 ${r2(b.within.chin[1][0])}, 차이 ${r3(d.stuffPlus[1][0])}, 95% 구간 ${ci(d.stuffPlus[1], r3, " ~ ")}). 런 밸류는 두 점수가 뚜렷하게 갈리지 않는다(${r2(b.within.stuffPlus[2][0])} 대 ${r2(b.within.chin[2][0])}, 차이 ${s3(d.stuffPlus[2][0])}, ${ci(d.stuffPlus[2], r3, " ~ ")}). 타구 질은 어느 점수에게도 어렵다. 타구 xwOBA는 해마다 r = ${r2(r.nextSeason.yoy.xc)} 정도만 되풀이되고, Stuff+도 같은 구종 안에서는 ${r2(b.within.stuffPlus[1][0])}에 그친다. 그래도 Stuff+가 앞서는 이유는 두 가지다. 하나는 무엇을 재기로 했느냐다. 이 글의 타깃은 파울을 빼는데(싱커 상대 스윙의 ${p0(r.swingRV.SI.share.foul)}%), 런 밸류에 맞춰 만든 Stuff+는 파울까지 센다. 다른 하나는 CHIN 자체의 오차다. CHIN은 자기 타깃 기준으로도 싱커를 약 ${r.pitchTypes.find((x) => x.pt === "SI")!.bias.toFixed(1)}점 낮게 본다(8절). 헛스윙 경로는 공개 점수에 정보를 더한다. 같은 구종 안에서 Stuff+를 고정해도 헛스윙 경로와 헛스윙률 사이에 상관이 남는다(부분 ρ ${r2(b.partial.stuffPlus.wWhiff[0])}, ${ci(b.partial.stuffPlus.wWhiff, r2, " ~ ")}). 같은 구종, 같은 Stuff+ 5분위 칸 안에서 헛스윙 경로가 큰 쪽 절반은 헛스윙률이 ${(b.bins.stuffPlus.whiff[0] * 100).toFixed(1)}%p 높았다(${ci(b.bins.stuffPlus.whiff, (v) => (v * 100).toFixed(1), " ~ ")}). 타구 경로는 타구 xwOBA에 대해 Stuff+에 보태는 정보가 거의 없고(부분 ρ ${r2(b.partial.stuffPlus.cXc[0])}, ${ci(b.partial.stuffPlus.cXc, r2, " ~ ")}), PitchingBot에는 조금 보탠다(${r2(b.partial.bot.cXc[0])}, ${ci(b.partial.bot.cXc, r2, " ~ ")}). 표 마지막 두 줄의 헤드 출력값도 경로와 결과가 같다. π̂는 헛스윙률 순위를 헛스윙 경로만큼 맞히고(${r2(b.within.pi[0][0])}), 타자 기준인 μ̂와 타구 xwOBA의 상관은 ${r2(b.within.mu[1][0])}에 그쳐 타구 경로만큼 약하다. 모두 2026년 한 시즌 안에서 본 관계이므로, CHIN이 공개 점수보다 다음 시즌을 더 잘 맞힌다는 증거는 되지 못한다.`;
    },
    fgSlider: "슬라이더·스위퍼",
    benchPairsTitle: "Stuff+는 같고 경로는 다른 공",
    benchPairs1: (r: Research) => {
      const p = r.benchmark.pairs;
      return `공개 점수로는 구별되지 않는 공들 사이에서 두 경로는 어떻게 갈릴까. 2026년 채점 투구 300구 이상인 같은 구종 공끼리, Stuff+ 차이가 1 이하이고 CHIN 점수 차이가 3점 이하인 쌍을 모았다(공 ${n(p.pitches)}개, 쌍 ${n(p.n)}개). 쌍마다 쏠림(헛스윙 경로 − 타구 경로)이 큰 쪽을 헛스윙형, 작은 쪽을 타구 억제형이라 부른다. 표에는 구종마다 쏠림 차이가 가장 큰 쌍을 고른 뒤, 그 차이가 큰 세 구종을 실었다.`;
    },
    benchPairsHead: ["공", "유형", "Stuff+", "구위", "헛스윙 경로", "타구 경로", "헛스윙률", "타구 xwOBA (BIP)"],
    benchLean: ["헛스윙형", "타구 억제형"],
    benchPairsCaption: (r: Research) =>
      `2026년. Stuff+는 FanGraphs 값(100 = 평균)이며 2026년 12월 17일에 내려받았다. FanGraphs는 슬라이더와 스위퍼를 나누지 않는다. 쌍 조건 : 같은 구종, 각각 채점 투구 300구 이상, Stuff+ 차이 1 이하, CHIN 점수 차이 3점 이하(전체 ${n(r.benchmark.pairs.n)}쌍). 표에는 구종마다 쏠림 차이가 가장 큰 쌍을 골라 그 차이가 큰 세 구종을 실었다. BIP = xwOBA가 있는 인플레이 타구.`,
    benchPairs2: (r: Research) => {
      const p = r.benchmark.pairs, dw = p.rows.map((x) => (x.w.whiff - x.c.whiff) * 100), ex = p.rows.find((x) => x.c.xc >= x.w.xc)!;
      return `세 쌍 모두 헛스윙형 공이 헛스윙을 더 많이 만들었다(${Math.min(...dw).toFixed(1)}~${Math.max(...dw).toFixed(1)}%p 차이). 타구 억제형 공이 더 약한 타구를 허용한 것은 세 쌍 중 두 쌍이다. 예외는 커브 쌍이다. 캐머런의 커브는 타구 억제형인데도 타구 xwOBA가 아리게티의 커브보다 높았다(${r3(ex.c.xc)} 대 ${r3(ex.w.xc)}). 전체 ${n(p.n)}쌍으로 넓히면 경향이 약해진다. 헛스윙형 공의 헛스윙률이 더 높은 경우가 ${p0(p.whiff)}%, 타구 억제형 공의 타구 xwOBA가 더 낮은 경우가 ${p0(p.xc)}%로, 타구 쪽은 반반 수준이다. 쏠림 차이가 10점 이상인 ${p.big.n}쌍에서는 각각 ${p.big.whiff}쌍, ${p.big.xc}쌍이다. 이 쌍들은 앞의 Stuff+ 칸 비교를 보여 주는 예시일 뿐 새로운 근거는 아니다. 공개 점수가 같게 보는 공 사이에서도 헛스윙 쪽 구분은 결과로 드러나지만, 타구 쪽 구분을 확인하려면 한 시즌보다 많은 타구가 필요하다.`;
    },
    benchCase: (r: Research) => {
      const c = r.benchmark.cases;
      return `두 공개 점수는 이 글 첫머리의 두 공을 두고도 엇갈린다. Stuff+는 배싯의 커브(${c.bassitt.sp})를 2026년 커브 가운데 백분위 ${pK(c.bassitt.spPct)}에, 마이어의 슬라이더(${c.meyer.sp})를 슬라이더 가운데 백분위 ${pK(c.meyer.spPct)}에 둔다. PitchingBot은 순서가 반대다(마이어 ${pK(c.meyer.botPct)}, 배싯 ${pK(c.bassitt.botPct)}). CHIN은 둘 다 자기 구종에서 위쪽에 둔다(${pK(c.meyer.chinPct)}, ${pK(c.bassitt.chinPct)}). 이 비교 전체가 그렇듯 여기서도 마이어의 슬라이더와 스위퍼는 FanGraphs 기준대로 합쳤다. 점수 하나로 나타내려면 헛스윙과 약한 타구의 가치를 어떻게 저울질할지 정해야 하는데, 두 공개 점수는 그 비중을 서로 다르게 정했다. 두 경로를 보면 각 공이 어느 쪽으로 이기는지 알 수 있다.`;
    },
    stabIntro:
      "쓸모 있는 점수라면 해마다 안정적이어야 하고, 다음 시즌에 대해서도 무언가를 알려 줘야 한다. 두 시즌 모두 채점 투구가 100구 이상인 투수별 구종을 골라 점수와 같은 공의 다음 시즌 헛스윙률을 비교했다. 2025→2026은 전향 시험으로, 2025년 점수로 모델이 학습하지 않은 시즌을 맞힌다. 2024→2025는 회고 시험이다. 2025년 결과가 곧 모델이 학습한 결과이기 때문이다.",
    stabHead: ["", "점수 r 25→26 (전향)", "다음 헛스윙률 ρ 25→26 (전향)", "점수 r 24→25 (회고)", "다음 헛스윙률 ρ 24→25 (회고)"],
    whiffItself: "헛스윙률 자체",
    stabCaption: (r: Research) =>
      `투수별 구종 ${n(r.stability.forward.groups)}개(전향), ${n(r.stability.retro.groups)}개(회고). '점수 r'은 같은 공의 평균 점수(또는 헛스윙률)를 이어진 두 시즌 사이에서 잰 Pearson 상관이고, '다음 헛스윙률'은 다음 시즌 헛스윙률과의 Spearman 상관이다. 전향 시험에서 점수가 다음 시즌 헛스윙률을 맞히는 정도는 헛스윙률 자체와 비슷하다(${r3(r.predictive.forward.chin)} 대 ${r3(r.predictive.forward.whiff)}).`,
    stabilizeTitle: "점수는 얼마나 빨리 안정되나",
    stabilize1: (r: Research) =>
      `반분 상관에 맞춘 신뢰도 모형으로 보면 구위 점수는 관측 헛스윙률보다 훨씬 빨리 안정될 수 있다. 2026 시즌 공마다 등판을 번갈아 둘로 나누면(투수별 구종 ${n(r.splitHalf.groups)}개, 구종 평균 제거) 두 반쪽은 점수에서 r ${r2(r.splitHalf.stuffR)}, 헛스윙률에서 r ${r2(r.splitHalf.whiffR)}만큼 일치한다. r(n) = n/(n + K)를 쓰면 신뢰도 0.5에 이르는 데 점수는 약 ${Math.round(r.splitHalf.stuffK)}구, 헛스윙률은 약 ${Math.round(r.splitHalf.whiffK)}번의 스윙이 필요하다.`,
    stabilize2:
      "외삽에 기댄 추정이므로 직접 재 보기도 했다. 공마다 서로 겹치지 않는 무작위 표본 두 개(투구 n개 또는 스윙 n번)를 뽑아 공들 사이의 상관을 계산하고, 이를 200번 반복했다.",
    curveSeries: ["구위 점수 (투구 n개)", "헛스윙률 (스윙 n번)"] as [string, string],
    curveLabels: {
      x: "표본 크기 n (로그 눈금)",
      y: "두 표본의 상관 r",
      ref: "신뢰도 0.5",
      aria: "표본 크기별 두 무작위 표본의 상관 : 구위 점수와 헛스윙률",
      hover: (nn: number, vals: string[]) => `n = ${nn} : 구위 점수 ${vals[0]}, 헛스윙률 ${vals[1]}`,
      hint: "그래프에 마우스를 올리거나 눌러 값을 본다.",
      table: "표로 보기 (신뢰도 모형 값 포함)",
      cols: ["n", "구위 점수 r (95% 범위)", "구위 모형", "헛스윙률 r (95% 범위)", "헛스윙률 모형"],
    },
    curveCaption: (r: Research) =>
      `2026년, 표본 두 개를 100씩 뽑을 수 있는 투수별 구종(구위 : 채점 투구 200구 이상 ${n(r.curve.stuff.groups)}개, 헛스윙률 : 스윙 200번 이상 ${n(r.curve.whiff.groups)}개). 구종 평균을 뺐다. 띠는 반복 200회의 2.5~97.5% 범위다.`,
    stabilize3: (r: Research) =>
      `직접 잰 곡선에서도 순서는 같고, 점수 쪽은 오히려 더 빠르다. 5구짜리 표본 두 개가 벌써 ${r2(r.curve.stuff.r[0])}만큼 일치하는 반면, 스윙 5번으로 잰 헛스윙률은 ${r2(r.curve.whiff.r[0])}에 그치고 0.5를 넘는 것은 스윙 50~100번 사이다. 다만 무작위 표본은 시즌 전체에서 섞어 뽑고 반분은 등판 단위로 나누므로 두 측정이 똑같지는 않다. 두 곡선은 서로 다른 공 집합에서 나왔기 때문에(점수 ${n(r.curve.stuff.groups)}개, 헛스윙률 ${n(r.curve.whiff.groups)}개) 차이의 일부는 어떤 공이 들어갔느냐의 차이일 수도 있다. 또 이 곡선이 재는 것은 일관성이다. 점수는 그 자체로 안정적인 물리량의 함수라서, 틀리더라도 안정적으로 틀릴 수 있다. 점수가 일찍부터 일관된다고 해서 정확하다는 보장까지 되지는 않는다.`,
    headsTitle: "헤드 출력값",
    heads: (r: Research) =>
      `두 헤드를 각자의 타깃과 맞춰 봤다. 2026년에 헛스윙이나 인플레이 타구로 끝난 투구에서 π̂의 평균과 실제 헛스윙 비율은 거의 같다(${r3(r.heads.piTarget)} 대 ${r3(r.heads.wOverWB)}). π̂ 십분위마다 둘의 차이는 ${r3(r.heads.deciles.maxGap)} 이내다(가장 낮은 십분위 ${r3(r.heads.deciles.lo[0])} 대 ${r3(r.heads.deciles.lo[1])}, 가장 높은 십분위 ${r3(r.heads.deciles.hi[0])} 대 ${r3(r.heads.deciles.hi[1])}). π̂를 스윙당 헛스윙률로 읽으면 안 된다. 모든 스윙으로 따지면 실제 헛스윙률은 더 낮다(${r3(r.heads.wOverSwing)}). 파울도 스윙이지만 학습 타깃에는 없기 때문이다. 그래도 300구 이상 공 ${n(r.groups2026.g300)}개에서 π̂는 일반적인 헛스윙률의 순위를 잘 맞힌다(ρ ${r2(r.heads.rhoPiWhiff)}). 타구 헤드도 인플레이 타구에서 μ̂의 평균과 실제 타구 가치 점수가 가깝다(${r3(r.heads.muBip)} 대 ${r3(r.heads.hitBip)}).`,
    pvTitle: "경로는 같은 구종 안에서도 맞는가",
    pvIntro: (r: Research) => {
      const w = r.pathValidity.rows.find((x) => x.key === "wWhiff")!, c = r.pathValidity.rows.find((x) => x.key === "cXc")!;
      return `구종을 섞어서 보면 헛스윙 경로는 헛스윙률과(ρ ${r2(w.pooled[0])}), 타구 경로는 타구 xwOBA와(ρ ${r2(c.pooled[0])}) 잘 맞는다. 하지만 이 숫자에는 구종 차이가 섞여 있다. 슬라이더는 싱커보다 헛스윙이 많고, 모델은 구종만 알아도 그 일부를 맞힐 수 있다. 아래 표는 구종 평균을 먼저 뺀 값을 함께 보여 준다.`;
    },
    pvHead: ["비교", "구종을 섞은 ρ", "구종 안 ρ"],
    pvLabels: {
      wWhiff: "헛스윙 경로 ~ 헛스윙률",
      piWhiff: "헛스윙 헤드 π̂ ~ 헛스윙률",
      cXc: "타구 경로 ~ 타구 xwOBA",
      muXc: "타구 헤드 μ̂ ~ 타구 xwOBA",
      cBarrel: "타구 경로 ~ 배럴 비율",
      cGb: "타구 경로 ~ 땅볼 비율",
      cWhiff: "타구 경로 ~ 헛스윙률",
    } as Record<string, string>,
    pvCaption: (r: Research) =>
      `2026년, 채점 투구 300구 이상 투수별 구종 ${n(r.pathValidity.groups)}개. Spearman ρ와 투수 단위 부트스트랩 1,000회 95% 구간. 타구 경로는 타구 xwOBA·배럴 비율과 음의 상관일 때 좋다.`,
    pvRead: (r: Research) => {
      const row = (k: string) => r.pathValidity.rows.find((x) => x.key === k)!;
      const bt = (p: string) => r.pathValidity.byType.find((x) => x.pt === p)!;
      return `같은 구종 안에서도 두 경로 모두 뚜렷한 신호가 남지만 크기는 줄어든다(헛스윙 경로 ${r2(row("wWhiff").within[0])}, 타구 경로 ${r2(row("cXc").within[0])}). 구종별로 보면 타구 경로는 스위퍼(${r2(bt("ST").rho)}), 싱커(${r2(bt("SI").rho)}), 체인지업(${r2(bt("CH").rho)}), 슬라이더(${r2(bt("SL").rho)})에서 가장 잘 맞고, 커터(${r2(bt("FC").rho)})와 커브(${r2(bt("CU").rho)}, ${bt("CU").groups}개뿐)에서는 신호가 없다. 타구 경로가 땅볼만 재는 것도 아니다. 같은 구종 안에서 땅볼 비율과의 상관은 ${r2(row("cGb").within[0])} 수준이다. 헛스윙 쪽과도 겹친다(헛스윙률과 ρ ${r2(row("cWhiff").within[0])}). 타구를 약하게 만드는 공은 배트도 잘 피하는 편이다.`;
    },

    // 6. 2026 결과
    s6Title: "2026년 결과",
    sizeTitle: "CHIN 점수는 대부분 헛스윙 점수다",
    size: (r: Research) =>
      `2026 시즌 300구 이상 공을 두 경로로 찍어 보면 점수의 생김새가 드러난다. 헛스윙 경로는 표준편차 ${r.pathSize.groupSdW.toFixed(1)}점으로 넓게 퍼지고 타구 경로는 ${r.pathSize.groupSdC.toFixed(1)}점에 그친다. 공들이 세로보다 가로로 훨씬 넓게 흩어져 있으니, 40점과 60점의 차이는 대부분 헛스윙 경로에서 나온다. 두 경로는 서로 상쇄하지 않고 같은 방향으로 움직인다(r ${r2(r.pathSize.groupCorr)}).`,
    scatter: {
      x: "헛스윙 경로 (점수)",
      y: "타구 경로 (점수)",
      iso: (g: number) => `구위 ${g}`,
      aria: "2026 투수×구종 300구 이상의 헛스윙 경로와 타구 경로 산점도",
      hover: (p: Research["paths"][number], pt: string) =>
        `${p.name} · ${pt} : 구위 ${p.stuff.toFixed(1)}, 헛스윙 경로 ${sg(p.whiff_path)}, 타구 경로 ${sg(p.contact_path)}, 헛스윙률 ${p1(p["whiff%"])}%, 타구 xwOBA ${p.xc === null ? "-" : r3(p.xc)}`,
      hint: "점에 마우스를 올리거나 눌러 공을 본다.",
      table: "공 전체를 표로 보기",
      cols: ["공", "구위", "헛스윙 경로", "타구 경로", "헛스윙률", "타구 xwOBA"],
    },
    scatterCaption: (r: Research) =>
      `2026 정규시즌, 채점 투구 300구 이상 투수별 구종 ${n(r.groups2026.g300)}개. 점선은 총점이 같은 공을 잇는다(구위 = ${r.baseGrade.toFixed(1)} + 헛스윙 경로 + 타구 경로). 파란 점은 이 글에서 다루는 공이다.`,
    stableTitle: "타구 점수는 안정적이지만 타구 결과는 그렇지 않다",
    stable1: (r: Research) =>
      `타구 경로는 폭은 작아도 해마다 제멋대로 움직이지 않는다. 같은 공의 타구 경로는 2025년에서 2026년으로 r ${r2(r.nextSeason.yoy.c)}만큼 이어져 헛스윙 경로(${r2(r.nextSeason.yoy.w)})와 비슷하다. 타구 xwOBA는 ${r2(r.nextSeason.yoy.xc)}에 그쳤다. 컨택 결과는 해마다 출렁이지만 타구 경로를 만드는 물리량은 크게 변하지 않는다. 다만 점수가 안정적이라고 능력까지 안정적인 것은 아니다. 모델이 매번 같은 방향으로 틀릴 수도 있는데, 아래의 다음 시즌 시험이 이 점을 확인한다.`,
    stableHead: ["2025 → 2026", "구종을 섞은 ρ", "구종 안 ρ"],
    stableRows: ["헛스윙 경로 → 헛스윙률", "구위 점수 → 헛스윙률", "헛스윙률 → 헛스윙률", "타구 경로 → 타구 xwOBA", "구위 점수 → 타구 xwOBA", "타구 xwOBA → 타구 xwOBA"],
    stableCaption: (r: Research) =>
      `두 시즌 모두 채점 투구 100구 이상 투수별 구종 ${n(r.nextSeason.groups)}개. Spearman ρ와 투수 단위 부트스트랩 1,000회 95% 구간. 시즌 사이 상관 r : 헛스윙 경로 ${r3(r.nextSeason.yoy.w)}, 타구 경로 ${r3(r.nextSeason.yoy.c)}, 점수 ${r3(r.nextSeason.yoy.stuff)}, 헛스윙률 ${r3(r.nextSeason.yoy.whiff)}, 타구 xwOBA ${r3(r.nextSeason.yoy.xc)}.`,
    stable2: (r: Research) => {
      const c = r.nextSeason.contact, w = r.nextSeason.whiff;
      return `타구 쪽에서는 모델의 타구 경로가 직전 시즌 타구 xwOBA보다 다음 시즌 타구 xwOBA 순위를 조금 더 잘 맞힌다(|ρ| ${r3(-c.pooled.c[0])} 대 ${r3(c.pooled.self[0])}, 차이 ${s3(c.pooled.delta[0])}, 95% 구간 ${ci(c.pooled.delta, r3, " ~ ")}). 같은 구종 안에서는 둘 다 약하고(${r3(c.within.c[0])} 대 ${r3(c.within.self[0])}) 차이가 0과 구별되지 않는다(${s3(c.within.delta[0])}, ${ci(c.within.delta, r3, " ~ ")}). 헛스윙 쪽은 같은 구종 안에서 순서가 뒤집혀, 직전 시즌 헛스윙률이 헛스윙 경로보다 낫다(${r3(w.within.self[0])} 대 ${r3(w.within.w[0])}, 차이 ${s3(w.within.delta[0])}, ${ci(w.within.delta, r3, " ~ ")}). 표본이 충분히 쌓인 헛스윙률은 모델이 이기지 못한다. 모델의 장점은 몇 구만 보고도 그 근처까지 간다는 데 있다.`;
    },
    compTitle: "점수가 같으면 구성이 결과를 가르나",
    comp1: (r: Research) =>
      `마이어와 배싯의 사례가 던진 질문을 시험으로 옮겼다. 공의 쏠림을 R = 헛스윙 경로 − 타구 경로로 정의한다. 2025년 데이터(채점 투구 100구 이상 투수별 구종 ${n(r.sameGrade.whiff.nTrain)}개)로 두 모델을 적합한다. 하나는 점수와 구종으로 결과를 예측하고, 다른 하나는 여기에 쏠림을 더한다. 그다음 두 모델을 2026년 데이터(${n(r.sameGrade.whiff.nTest)}개)로 시험한다.`,
    comp2: (r: Research) => {
      const w = r.sameGrade.whiff, x = r.sameGrade.xc;
      return `헛스윙률에서는 점수가 같아도 쏠림이 결과와 관련이 있다. 헛스윙 경로 쪽으로 10점 쏠릴 때마다 2026년 헛스윙률이 ${sg(w.coef26[0] * 100)}%p 높았다(95% 구간 ${ci(w.coef26, (v) => (v * 100).toFixed(1), " ~ ")}, 2025년 적합에서는 ${sg(w.coef25 * 100)}). 하지만 예측력이 늘어나는 폭은 작고 통계적으로 확실하지 않다. 2025년으로 적합한 모델의 표본 밖 R²는 ${w.r2m0.toFixed(4)}에서 ${w.r2m1.toFixed(4)}까지 오르는 데 그친다(${w.dR2[0] >= 0 ? "+" : "−"}${Math.abs(w.dR2[0]).toFixed(4)}, 구간 ${w.dR2[1].toFixed(4)} ~ ${w.dR2[2].toFixed(4)}). 타구 xwOBA에서는 2025년 계수(${s3(x.coef25)})가 2026년에 이어지지 않았고(2026 : ${s3(x.coef26[0])}, ${ci(x.coef26, r3, " ~ ")}), 쏠림을 넣으면 표본 밖 적합이 오히려 나빠졌다(R² ${x.dR2[0].toFixed(3)}).`;
    },
    comp3: "회귀를 쓰지 않아도 같은 결과가 보인다. 구종과 점수 수준(구종 + 점수의 2차식)을 맞춘 뒤 2026년 공들을 쏠림에 따라 셋으로 나누고, 묶음마다 결과가 점수로 기대한 값과 얼마나 다른지 비교했다.",
    tercileLabels: ["타구 쪽 1/3", "가운데 1/3", "헛스윙 쪽 1/3"],
    tercilePanels: ["헛스윙률 차이 (%p)", "타구 xwOBA 차이"] as [string, string],
    tercileAria: "같은 점수에서 쏠림 삼분위별 헛스윙률과 타구 xwOBA 차이",
    tercileCaption: (r: Research) =>
      `2026년, 채점 투구 100구 이상 투수별 구종 ${n(r.sameGrade.whiff.nTest)}개(묶음별 ${r.sameGrade.terciles.groups.join(", ")}개). 점은 점수와 구종으로 기대한 값과의 평균 차이, 선은 투수 단위 부트스트랩 1,000회 95% 구간이다. 묶음 사이의 평균 점수 차이는 작다(${r.sameGrade.terciles.stuff.map((v) => sg(v, 2)).join(", ")}점).`,
    comp4: (r: Research) => {
      const t = r.sameGrade.terciles;
      return `헛스윙 쪽 공은 기대 헛스윙률을 ${(t.whiff[2][0] * 100).toFixed(1)}%p 넘었고, 타구 쪽 공은 ${(Math.abs(t.whiff[0][0]) * 100).toFixed(1)}%p 모자랐다. 타구 xwOBA에서는 세 묶음의 차이가 ${r3(Math.max(...t.xc.map((x) => x[0])) - Math.min(...t.xc.map((x) => x[0])))} 이내이고 모든 구간이 0을 지난다. 땅볼 비율도 갈리지 않는다. 세 묶음의 차이가 ${((Math.max(...t.gb.map((x) => x[0])) - Math.min(...t.gb.map((x) => x[0]))) * 100).toFixed(1)}%p 이내${t.gb.every((x) => x[1] < 0 && x[2] > 0) ? "이고 모든 구간이 0을 지난다" : "다"}. 점수가 같을 때 경로 구성은 헛스윙에 대해서는 정보를 주지만, 타구 질은 한 시즌 타구만으로 판단할 수 없다.`;
    },
    leadersTitle: "경로별 상위",
    whiffLeaders: "헛스윙 경로 상위, 2026",
    contactLeaders: "타구 경로 상위, 2026",
    leadersSub: "채점 투구 300구 이상 투수별 구종. 경로는 기준 점수 49.4점에서 더하거나 뺀 점수이고, BIP는 xwOBA가 있는 인플레이 타구 수다.",
    leaderCols: ["공", "구위", "헛스윙 경로", "타구 경로", "헛스윙률", "타구 xwOBA", "BIP"],
    leadersNote:
      "타구 xwOBA 열은 조심해서 읽어야 한다. 인플레이 타구가 60개 남짓이면 한 공의 타구 xwOBA 95% 구간은 대략 ±.07~.09다. 리버라토어의 커브(타구 35개, .450)가 타구 목록에 들어 있는 것도 그래서다. 이런 경우는 9절에서 다룬다.",
    findRead:
      "헛스윙 목록은 대부분 슬라이더, 스위퍼, 커브다. 타구 목록은 구종이 섞여 있고, 테일러 로저스의 스위퍼(20.2%)나 마이클 와카의 체인지업(25.2%)처럼 헛스윙률이 평범한 공도 있다.",

    // 7. 물리량으로 본 이유
    s7Title: "왜 그럴까 : 사례 뒤의 물리량",
    s7a: "점수는 경로뿐 아니라 요인별로도 나뉘기 때문에, 마이어와 배싯의 차이를 구체적인 특성까지 따라가 볼 수 있다. 표는 요인 묶음마다 두 경로에 더한 몫이다. 묶음의 숫자에는 그 묶음이 속한 조합 항의 몫도 들어 있다.",
    factorHead: ["요인 묶음", "마이어 : 헛스윙", "마이어 : 타구", "배싯 : 헛스윙", "배싯 : 타구"],
    totalLabel: "합계",
    factorCaption: "2026년, 구위 점수 단위. 합계는 1절의 경로 값과 같다(반올림 차이 제외).",
    physHead: ["", "마이어 스위퍼", "배싯 커브"],
    physRows: ["구속 (mph)", "수직 무브먼트 (in)", "수평 무브먼트, 글러브 쪽 (in)", "진입각, 높이 보정 (°)", "회전 (rpm)", "팔 각도 (°)", "익스텐션 (ft)", "주 직구 대비 구속 (mph)", "주 직구 대비 수직 무브먼트 (in)", "주 직구 대비 수평 무브먼트 (in)"],
    physCaption: "2026년, 채점 투구 평균. 좌투수의 수평 값은 부호를 뒤집었다.",
    s7b: (r: Research) => {
      const fm = r.cases.factors.meyer, fb = r.cases.factors.bassitt, pm = r.cases.physics.meyer, pb = r.cases.physics.bassitt;
      return `마이어의 헛스윙 경로는 회전(${sg(fm[6][0])})과 수직 무브먼트(${sg(fm[1][0])})에서 나온다. 회전수 ${n(pm.spin)} rpm, 구속 ${pm.velo.toFixed(0)} mph에 직구보다 ${Math.abs(pm.divb).toFixed(1)}인치 더 떨어지는 스위퍼다. 배싯의 점수는 구속 묶음에서 나오는데, 이 묶음에는 직구와의 구속 차이가 들어 있다. 직구보다 ${Math.abs(pb.dv).toFixed(0)} mph 느린 ${pb.velo.toFixed(0)} mph 커브가 헛스윙 경로로 ${sg(fb[0][0])}점, 타구 경로로 ${sg(fb[0][1])}점을 더한다. 이 묶음 하나가 배싯 타구 경로의 절반 이상을 차지한다. 모델은 느리고 크게 휘는 커브를 치기 어려울 뿐 아니라 제대로 맞히기도 어려운 공으로 본다.`;
    },
    s7c: (r: Research) => {
      const tm = r.cases.topSets.meyer[0], tb = r.cases.topSets.bassitt;
      return `조합 항은 클 수도 있고 부호도 제각각이다. 구속 × 수직 무브먼트 항은 마이어의 스위퍼에 ${sg(tm.pts)}점을 더하고 배싯의 커브에서는 ${Math.abs(tb[0].pts).toFixed(1)}점을 뺀다(구속 × 수평 무브먼트도 ${sg(tb[1].pts)}점). 배싯은 이 손실을 큰 단일 요인 항으로 메운다. 2026년 투구 전체에서도 평균 효과가 가장 큰 조합은 구속 × 수직 무브먼트다.`;
    },
    interTitle: "어떤 조합이 중요한가",
    interHead: ["요인 조합", "평균 |효과| (구위 점수)"],
    interCaption: "2026 정규시즌, 채점 투구. 묶음 하나만 적힌 줄은 그 묶음 안의 상호작용이다(예 : 구속과 주 직구 대비 구속 차이).",
    within: (g: string) => `${g} 내부`,

    // 8. 싱커 질문
    s8Title: "싱커를 둘러싼 질문",
    s8Quote: "싱커는 나쁜 공인가, 아니면 지금의 구위 정의가 헛스윙 쪽으로 기울어 있는가?",
    s8a: (r: Research) => {
      const si = r.pitchTypes.find((x) => x.pt === "SI")!;
      return `싱커는 CHIN에서 평균 ${si.stuff.toFixed(1)}점으로 모든 구종 가운데 가장 낮다(LightGBM : ${si.lgbm.toFixed(1)}). 차이는 거의 다 헛스윙 경로에서 나오고(${sg(si.w)}점), 타구 경로로 만회하는 몫은 거의 없다(${sg(si.c)}). 표에 구종별 점수와 실제 결과를 나란히 놓았다.`;
    },
    ptHead: ["구종", "구위", "헛스윙 경로", "타구 경로", "헛스윙률", "파울/스윙", "타구 xwOBA", "땅볼 비율", "실점 억제/100 스윙", "자기 타깃 대비 편향"],
    ptCaption:
      "2026년, 채점 투구, 5,000구 이상 던진 구종. '실점 억제/100 스윙'은 투수 관점의 Statcast 런 밸류를 스윙 100번당으로 센 값이며 헛스윙, 파울, 인플레이를 모두 포함한다. '자기 타깃 대비 편향'은 그 구종의 예측이 실제 학습 타깃(헛스윙 0, 인플레이 = 타구 가치 점수)과 같아지도록 옮겼을 때 평균 점수가 움직이는 크기다. 양수면 모델이 그 구종을 낮게 매긴다는 뜻이다.",
    s8b: (r: Research) => {
      const s = r.swingRV, pt = (p: string) => r.pitchTypes.find((x) => x.pt === p)!;
      return `이유 하나는 타깃의 정의에 있다. 학습 타깃은 헛스윙을 0으로 세고 파울은 보지 않는다. 싱커 상대 스윙의 ${p0(s.SI.share.foul)}%가 파울이고 헛스윙은 ${p0(s.SI.share.whiff)}%뿐이다. 스윙 결과를 모두 세면 싱커는 스윙 100번당 ${pt("SI").rvSw.toFixed(2)}점을 막아 포심(${pt("FF").rvSw.toFixed(2)})이나 커브(${pt("CU").rvSw.toFixed(2)})보다 많다. 헛스윙으로 ${s.SI.whiff.toFixed(2)}, 파울로 ${s.SI.foul.toFixed(2)}를 벌고 인플레이에서는 ${sg(s.SI.bip, 2)}에 그쳐, 컨택에서 잃는 몫이 세 구종 가운데 가장 작다(포심 ${sg(s.FF.bip, 2)}, 커브 ${sg(s.CU.bip, 2)}). 다만 파울만으로는 설명되지 않는다. 포심은 스윙의 ${p0(s.FF.share.foul)}%가 파울로 싱커보다 많다. 싱커를 다른 구종과 가르는 것은 적은 헛스윙과 작은 컨택 손실의 조합이고, 헛스윙을 중심으로 만든 타깃에는 파울의 가치가 들어갈 자리가 없다. 런 밸류는 공의 질뿐 아니라 카운트와 쓰임새에도 달려 있으므로, 이 비교는 싱커의 결과를 기술할 뿐 점수로 쓸 수는 없다.`;
    },
    s8out: (r: Research) => {
      const bt = r.benchmark.byType, f = (p: string) => bt.find((x) => x.pt === p)!, si = f("SI"), cu = f("CU"), kc = f("KC");
      return `런 밸류로 학습한 외부 점수는 싱커를 다르게 본다. FanGraphs와 연결된 2026년 투수별 구종 ${n(r.benchmark.groups)}개를 한꺼번에 줄 세우면, 평균적인 싱커는 CHIN 점수로 백분위 ${pK(si.chin[0])}(95% 구간 ${ci(si.chin, pK, " ~ ")}), 헛스윙률로 백분위 ${pK(si.whiff[0])}에 있다. 반면 Stuff+로는 ${pK(si.sp[0])}(${ci(si.sp, pK, " ~ ")}), 타구 xwOBA로는 ${pK(si.xc[0])}, 100구당 런 밸류로는 ${pK(si.rv[0])}(${ci(si.rv, pK, " ~ ")})에 있다. 런 밸류에 맞춰 학습한 Stuff+는 평균 싱커를 전체 공의 한가운데에 두고, 싱커의 실제 결과도 그 근처다. CHIN이 싱커를 바닥 가까이 두는 것은 타깃이 주로 헛스윙을 재기 때문이고, 같은 타깃으로 학습한 LightGBM도 마찬가지다(${pK(si.lgbm[0])}). 커브와 너클 커브는 반대다. CHIN은 백분위 ${pK(cu.chin[0])}, ${pK(kc.chin[0])}에 두지만 런 밸류로는 ${pK(cu.rv[0])}, ${pK(kc.rv[0])}에 그친다.`;
    },
    byTypeHead: ["구종", "CHIN", "LightGBM", "Stuff+", "헛스윙률", "타구 xwOBA", "런 밸류/100구"],
    byTypeCaption: (r: Research) => {
      const b = r.benchmark.byType.map((x) => x.bot[0]);
      return `2026년, FanGraphs와 연결된 채점 투구 100구 이상 투수별 구종 ${n(r.benchmark.groups)}개. 열마다 전체를 한꺼번에 백분위로 줄 세웠고(높을수록 좋음, 타구 xwOBA는 낮을수록 높은 백분위), 칸에는 그 구종의 평균을 적었다. 50이 전체 공의 한가운데다. 슬라이더에는 스위퍼가 들어 있다. 런 밸류는 투수 관점의 채점 투구 100구당 값이다. PitchingBot은 표에서 뺐다. PitchingBot의 구종별 점수는 모든 구종에서 평균이 한가운데 근처여서(백분위 ${pK(Math.min(...b))} ~ ${pK(Math.max(...b))}) 구종 사이의 위치를 알려 주지 않는다.`;
    },
    s8c: (r: Research) => {
      const tc = r.targetCheck.SI, pt = (p: string) => r.pitchTypes.find((x) => x.pt === p)!;
      return `다른 이유는 모델에 있다. 자기 타깃과 비교해도 CHIN은 싱커를 실제보다 나쁘게 예측한다(타깃 투구 평균 예측 ${r3(tc.pred)} 대 실제 ${r3(tc.real)}). 점수로 옮기면 약 ${pt("SI").bias.toFixed(1)}점 낮다. 커브는 반대로 ${Math.abs(pt("CU").bias).toFixed(1)}점 높고, 너클 커브는 ${Math.abs(pt("KC").bias).toFixed(1)}점으로 더 높다. 스플리터(${sg(pt("FS").bias)}), 체인지업(${sg(pt("CH").bias)}), 커터(${sg(pt("FC").bias)})도 자기 타깃보다 낮게 매겨지고, 포심과 슬라이더는 0.5점 안쪽이다.`;
    },
    s8d: (r: Research) => {
      const w = r.sinkerWithin;
      return `같은 싱커끼리 비교하면 타구 경로가 제 역할을 한다. 300구 이상 싱커 ${w.groups}개에서 타구 경로와 타구 xwOBA의 상관은 구종별 결과 가운데 강한 편이고(${r2(w.cXc[0])}, 95% 구간 ${ci(w.cXc, r2, " ~ ")}), 땅볼 비율과의 상관은 ${r2(w.cGb[0])} 수준이다(${ci(w.cGb, r2, " ~ ")}). 모델은 좋은 싱커와 나쁜 싱커를 가려낸다. 다만 그 전부를 낮은 자리에 놓을 뿐이다.`;
    },
    sinkerHead: ["싱커", "구위", "싱커 중 구위 백분위", "타구 경로", "싱커 중 μ̂ 백분위", "헛스윙률", "타구 xwOBA", "땅볼 비율", "BIP"],
    sinkerCaption: (r: Research) =>
      `2026년, 채점 투구 300구 이상이고 인플레이 타구가 100개 이상인 싱커를 타구 xwOBA가 낮은 순서로 정렬했다. 백분위는 300구 이상 싱커 ${r.sinkerWithin.groups}개 안에서의 순위다(높을수록 좋음). 모두 50점 아래다.`,
    s8e: "그렇다면 싱커는 나쁜 공인가? 런 밸류로 보면 그렇지 않다. 런 밸류에 맞춰 학습한 Stuff+도, 싱커의 실제 결과도 평균 싱커를 전체 공의 한가운데에 둔다. 싱커의 낮은 점수는 헛스윙을 중시하는 타깃과 CHIN의 체계적인 보정 오차가 함께 반영된 결과일 뿐, 야구적 가치가 없다는 뜻이 아니다. 파울을 타깃에 넣어 모델을 다시 학습해 보지는 않았으므로, 그렇게 했을 때 싱커 점수가 얼마나 오를지는 알 수 없다. 싱커의 점수는 '전체 공과 비교해 이 공이 배트를 얼마나 피하고 피해를 얼마나 줄이는가'로 읽어야 공정하고, '이 공이 얼마나 값진가'로 읽어서는 안 된다. 파울과 약한 타구의 가치를 런 밸류로 반영하는 타깃이나 구종 안 척도를 쓰면 이 문제를 다룰 수 있다. 지금 점수 가운데 싱커를 이미 제대로 줄 세우는 부분은 타구 경로다.",

    // 9. 모델이 틀릴 때
    s9Title: "모델이 틀릴 때",
    s9a: (r: Research) => {
      const lb = r.counter.rows[0], bb = r.counter.rows[1];
      return `타구 목록에 오른 공 가운데에도 강한 타구를 허용한 공이 있다. 매튜 리버라토어의 커브는 2026년 타구 경로 4위(${sg(lb.c)})인데도 타구 xwOBA가 ${r3(lb.xc)}까지 올랐다. 태너 비비의 싱커(${sg(bb.c)})도 ${r3(bb.xc)}에 이르렀다. 가능한 설명 네 가지를 시험했다.`;
    },
    ceHead: ["공", "타구 경로", "BIP", "타구 xwOBA (95% 구간)", "기대값", "z", "2025 타구 xwOBA (BIP)"],
    ceCaption: (r: Research) =>
      `2026년. '기대값'은 인플레이 타구의 타구 헤드 평균으로 예측한 타구 xwOBA로, 같은 구종 안에서 적합했다(채점 투구 300구 이상이고 타구 50개 이상인 투수별 구종 ${n(r.counter.groups)}개, 타구 수 가중). z = (실제 − 기대) / 표준오차이고, 구간은 ±1.96 표준오차다. 리버라토어(타구 35개)에도 같은 적합을 썼다.`,
    ceItems: (r: Research) => {
      const c = r.counter, lb = c.rows[0], bb = c.rows[1], cs = r.benchmark.cases;
      return [
        ["잡음.", `단순한 가정(타구끼리 독립이고, 같은 2026년 데이터로 적합한 기대값을 참값으로 취급)을 두면 표본 오차는 공 ${n(c.groups)}개의 '실제 − 기대' 분산 가운데 약 ${p0(c.noiseShare)}%를 설명하고, 1.96 표준오차 넘게 빗나간 공은 ${p1(c.shareZ)}%다(우연이라면 5%). 이 ${p0(c.noiseShare)}%는 대략의 기준일 뿐 식별된 비율은 아니다. 같은 경기·같은 타자 안에서 타구끼리 얽히는 의존성과 기대값의 불확실성을 반영하지 않았기 때문이다. 리버라토어의 커브가 잡음의 사례다(타구 ${lb.bip}개, 구간 ${r3(lb.lo)} ~ ${r3(lb.hi)}, z ${lb.z.toFixed(1)}, 2025년 ${r3(lb.xc25)}). 공개 점수들도 이 공을 좋게 봤다. Stuff+ ${cs.liberatore.sp}(커브 가운데 백분위 ${pK(cs.liberatore.spPct)}), PitchingBot ${cs.liberatore.bot}(백분위 ${pK(cs.liberatore.botPct)}). 세 점수 모두 이 공의 물리량을 좋게 읽는데, 타구 ${lb.bip}개로는 그 반대를 말하기 어렵다.`],
        ["코스.", `모델은 설계상 코스를 보지 않는다. 빗나간 정도를 한가운데 비율, 존 안 비율, 평균 높이와 좌우 위치로 회귀하면 분산의 ${p1(c.locationR2)}%만 설명된다. 집계한 코스 지표로는 빗나감을 거의 설명하지 못한다는 뜻이다. 다만 투구 단위의 비선형 코스 효과나 타자와의 상호작용까지 배제할 수는 없다.`],
        ["타깃 불일치.", `학습 타깃(타구 가치)과 타구 xwOBA는 잘 맞는다. 같은 구종 안에서 한 공의 실제 타구 가치와 타구 xwOBA의 상관은 ${r2(c.rhoHitXc)} 수준이다. 두 경로가 얽혀서 생긴 문제도 아니다. 같은 구종 안에서 타구 경로와 타구 헤드는 공의 순위를 거의 똑같이 매긴다(ρ −.99).`],
        ["진짜 빗나감.", `비비의 싱커는 진짜 빗나감으로 보이는 유일한 사례다. 타구 ${bb.bip}개에서 실제 타구 xwOBA가 기대보다 크게 높았고(기대 ${r3(bb.exp)} 대 실제 ${r3(bb.xc)}, z ${bb.z.toFixed(1)}), 평균 타구 속도는 ${c.bibee.ev.toFixed(1)} mph, 발사각은 ${c.bibee.la.toFixed(1)}°다. 2025년에는 타구 ${bb.bip25}개에서 모델 기대에 가까웠다(${r3(bb.xc25)}). 2026년은 물리량이 담지 못한 변화였을 수도, 그냥 나쁜 한 해였을 수도 있다. 한 시즌만으로는 둘을 가를 수 없다. 공개 점수도 이 공에서는 엇갈린다. Stuff+는 싱커 가운데 백분위 ${pK(cs.bibee.spPct)}, PitchingBot은 ${pK(cs.bibee.botPct)}에 두고, CHIN은 ${pK(cs.bibee.chinPct)}에 둔다.`],
      ] as [string, string][];
    },
    s9b: "정리하면, 관찰된 빗나감의 상당 부분은 표본 변동으로 보인다. 그래서 타구 경로는 한 시즌 타구 xwOBA가 보여 주는 것보다 더 자주 맞을 가능성이 크다. 이번 시험에서 집계 코스 지표와 타깃 불일치가 설명하는 몫은 작았지만, 더 세밀한 코스 효과나 모델 설정의 오류는 배제할 수 없다.",

    // 10. 결론
    conclTitle: "결론 : 구위 점수는 무엇을 재고 있나",
    concl: (r: Research) => {
      const si = r.benchmark.byType.find((x) => x.pt === "SI")!, wv = r.pathValidity.rows.find((x) => x.key === "wWhiff")!;
      return [
        `같은 구위 점수를 받은 두 공도 전혀 다른 이유로 그 점수를 받을 수 있다. CHIN의 점수를 헛스윙 경로와 타구 경로로 나누면 그 차이가 보이고, 이 설명은 헛스윙 쪽에서 가장 탄탄하다. 같은 구종 안에서 헛스윙 경로와 헛스윙률의 상관은 ρ ${r2(wv.within[0])}에 이르고, Stuff+가 비슷한 공끼리 비교해도 헛스윙 경로가 큰 쪽 절반의 헛스윙률이 ${(r.benchmark.bins.stuffPlus.whiff[0] * 100).toFixed(1)}%p 높았다. 타구 억제 쪽 근거는 유망하지만 아직 결론을 내리기 이르다. 타구 점수는 시즌 사이에 안정적이지만(r ${r2(r.nextSeason.yoy.c)}), 한 시즌 타구 결과는 너무 흔들려서 이 점수가 능력을 재는지 확인하기 어렵다. 점수가 같을 때 타구 xwOBA에 대한 추가 정보가 있다는 것도 확인되지 않았다.`,
        `싱커는 더 넓은 문제를 보여 준다. CHIN은 평균 싱커를 전체 공 가운데 백분위 ${pK(si.chin[0])}에 두고, 런 밸류에 맞춰 학습한 Stuff+는 ${pK(si.sp[0])}에 둔다. 공의 점수는 물리량뿐 아니라 성공을 어떻게 정의하느냐에도 달려 있다.`,
        "그렇다면 구위 모델이 다음에 물어야 할 것은 어느 공이 더 좋은가에서 그치지 않을지 모른다. 무엇이 그 공을 좋게 만드는지, 그리고 그것이 애초에 재려던 것인지도 함께 물어야 한다.",
      ];
    },

    limitTitle: "한계",
    limits: (r: Research) => {
      const pt = (p: string) => r.pitchTypes.find((x) => x.pt === p)!, s = r.sensitivity;
      return [
        `구종 편향. 자기 타깃과 비교해 싱커는 약 ${pt("SI").bias.toFixed(1)}점 낮게, 커브는 ${Math.abs(pt("CU").bias).toFixed(1)}점 높게 매겨진다(8절). 런 밸류에 맞춘 Stuff+에는 이런 싱커 차이가 없다. 구종을 넘나들며 비교하기 전에 같은 구종 안에서 먼저 비교하는 편이 안전하다.`,
        `타구 질이 약점이다. CHIN과 타구 xwOBA의 상관(${r3(r.validity.y2026.chin.xwobacon)})은 LightGBM(${r3(r.validity.y2026.lgbm.xwobacon)})보다 약하고, 같은 구종 안에서는 Stuff+보다 약하며(${r2(r.benchmark.within.chin[1][0])} 대 ${r2(r.benchmark.within.stuffPlus[1][0])}), 구종 안 타구 경로 신호도 작다(${r2(r.pathValidity.rows.find((x) => x.key === "cXc")!.within[0])}).`,
        "외부 비교의 한계. FanGraphs 점수는 직접 내려받아 선수 이름으로 연결했고, 슬라이더와 스위퍼를 합쳤다. Stuff+와 PitchingBot은 CHIN과 달리 런 밸류를 맞히려고 만든 모델이고, 그 2026년 값이 2026년 결과로 학습됐는지는 알 수 없다. FanGraphs 원자료는 저장소에 다시 배포하지 않는다.",
        `2026년 측정 변화. 2026 Statcast는 투구 위치를 홈플레이트 앞면이 아닌 가운데에서 재고, 스트라이크존 위·아래 경계는 자동 볼 판정(ABS)의 고정 존을 따른다. 점수는 위치를 입력으로 쓰지 않지만 진입각 보정과 waste 판정에는 위치가 쓰인다. 2026년 좌표를 궤적을 따라 앞면 기준으로 되돌려(평균 이동 ${s.dz.toFixed(2)} ft) 다시 점수를 매기면 점수는 평균 ${sg(s.meanDelta, 2)}점 움직인다(표준편차 ${s.sdDelta.toFixed(2)}, r ${r3(s.r)}). 커브는 ${sg(s.byType.CU)}점, 너클 커브는 ${sg(s.byType.KC)}점 움직였다. 300구 이상 공의 평균 점수는 순위 상관이 ρ ${String(s.rhoGroup300).replace(/^0/, "")}에 이르고(최대 변화 ${s.maxGroupDelta.toFixed(1)}점), 헛스윙률 ρ는 ${r3(s.rhoWhiff[0])}에서 ${r3(s.rhoWhiff[1])}로 바뀌며, 타구 xwOBA ρ는 그대로다. waste 판정이 바뀐 투구는 ${n(s.wasteChanged)}구다. ABS 존 경계는 되돌릴 수 없어 그 영향은 점검하지 못했다.`,
        "구위는 투구 가치의 전부가 아니다. 코스, 볼배합, 디셉션, 카운트는 일부러 뺐다. 점수가 높아도 공을 잘못 쓸 수 있고, 싱커가 맡는 역할은 점수에 다 담기지 않는다.",
        "학습 시즌 하나, 시드 하나, 결과 시즌 하나. 모델은 2025년 한 시즌과 난수 시드 하나로 학습했고, 결과 대부분은 2026년 한 시즌에 기댄다. 모델 변형을 고를 때 2026년 결과를 참고했다(3절).",
        "분해는 설명 도구다. 경로 기여는 기준 투구와 곱을 나누는 대칭 규칙에 따라 달라지며, 인과 효과를 뜻하지 않는다.",
      ];
    },

    // 12. 재현
    reproTitle: "재현 방법",
    repro: (r: Research) =>
      `코드는 GitHub에 공개돼 있다. 데이터 파이프라인, CHIN 모델, export 스크립트, 그리고 이 판의 모든 수치를 만든 검증 스크립트(experiments/sabr_validation_v2.py)가 들어 있다. 모델 ${r.model.name}, 체크포인트 ${r.model.ckpt}, 시드 ${r.model.seed}를 썼다. 표와 그림마다 CSV가 하나씩 outputs/sabr_v2에 있다. 저장소 태그 sabr-manuscript-v2.5가 이 판을 고정하고, ${fmtKoDate(r.published)} 원본은 태그 sabr-manuscript-v1과 docs/sabr/manuscript_v1에 있다. GitHub Actions 작업이 매일 새 Statcast 데이터를 받아 점수를 매기고 사이트를 다시 배포한다.`,
    links: [
      ["Stuff Lab 홈", "/"],
      ["공마다 점수 근거 보기", "/explain"],
      ["GitHub 코드", "https://github.com/yongwon38/mlb_prediction"],
      ["검증 스크립트 (v2)", "https://github.com/yongwon38/mlb_prediction/blob/main/experiments/sabr_validation_v2.py"],
      ["외부 비교 스크립트", "https://github.com/yongwon38/mlb_prediction/blob/main/experiments/sabr_benchmark_fg.py"],
      ["결과 표 (CSV)", "https://github.com/yongwon38/mlb_prediction/tree/main/outputs/sabr_v2"],
      ["12월 16일 원본", "https://github.com/yongwon38/mlb_prediction/tree/main/docs/sabr/manuscript_v1"],
    ] as [string, string][],
    refsTitle: "참고 자료",
    refs: [
      ["Grove, C. “PitchingBot Pitch Modeling Primer.” FanGraphs Library, 2023.", "https://library.fangraphs.com/pitching/pitchingbot-pitch-modeling-primer/"],
      ["Clemens, B. “The Spiciest Meatballs of 2024.” FanGraphs, August 14, 2024.", "https://blogs.fangraphs.com/the-spiciest-meatballs-of-2024/"],
      ["“Stuff+, Location+, and Pitching+ Primer.” FanGraphs Library.", "https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/"],
      ["Nestico, T. “Modelling tjStuff+ v3.0.” Medium.", "https://medium.com/@thomasjamesnestico/modelling-tjstuff-v3-0-10b48294c7fb"],
      ["FanGraphs. 2026 pitching leaderboards, Stuff+ and PitchingBot by pitch type. 2026년 12월 17일 내려받음.", "https://www.fangraphs.com/leaders/major-league"],
    ] as [string, string][],
    citeTitle: "인용",
    cite: (pub: string, rev: string) =>
      `Choi, Yongwon. "Two Ways to Win: What a Single Stuff Grade Hides." Stuff Lab, ${fmtEnDate(pub)} (revised ${fmtEnDate(rev)}). https://stuff-lab.vercel.app/research`,
  },

  common: {
    loadError: (e: string) => `데이터 로드 실패: ${e}`,
    seasonLoading: "불러오는 중…",
    noRecord: "이 시즌 기록 없음",
    noScored: "구위 점수가 있는 투구 없음",
    pitches: (x: number) => `${n(x)}구`,
    throws: (h: "L" | "R"): string => (h === "R" ? "우투" : "좌투"),
    side: (lhb: boolean): string => (lhb ? "좌타" : "우타"),
    season: (s: number | null) => `${s} 시즌`,
    inning: (i: number) => `${i}회`,
    ip: (s: string) => `${s}이닝`,
    count: (b: number, k: number) => `${b}-${k} 카운트`,
    stuff: "구위",
    stuffOf: (s: string) => `구위 ${s}`,
    avgStuff: "평균 구위",
    league: "리그",
    all: "전체",
    pitch: "구종",
    result: "결과",
    velo: "구속",
    ba: "피안타율",
    slg: "피장타율",
    xwoba: "피xwOBA",
    savantFeed: "Savant 게임피드",
    unscored: "점수 없음",
    points: (v: string) => `${v}점`,
    month: (m: number) => `${m}월`,
  },

  // 데이터 코드 -> 이름 (meta.json · league.json 의 한국어 값 대신 사용)
  gameTypes: ["정규시즌", "포스트시즌", "시범경기"],
  rounds: { R: "정규시즌", S: "시범경기", F: "와일드카드", D: "디비전시리즈", L: "챔피언십시리즈", W: "월드시리즈" } as Record<string, string>,
  groups: ["구속", "수직 무브먼트", "수평 무브먼트", "진입각", "릴리스 위치", "익스텐션", "회전", "구종·투구손"],
  /** 구종을 모델에서 뺀 버전(v4)의 마지막 요인 */
  handOnly: "투구손",
  feat: {
    v: "구속",
    ivb: "수직 무브먼트(IVB)",
    hb: "수평 무브먼트",
    spin: "회전수",
    axis: "회전축",
    vaa: "VAA(수직 진입각)",
    haa: "HAA(수평 진입각)",
    havaa: "HAVAA(높이 보정 VAA)",
    hahaa: "보정 HAA",
    ext: "익스텐션",
    rz: "릴리스 높이",
    arm: "팔 각도",
  } as Record<string, string>,

  results: ["볼", "루킹 스트라이크", "헛스윙", "파울", "인플레이 아웃", "1루타", "2루타", "3루타", "홈런", "사구"],
  paEvents: ["", "아웃", "삼진", "1루타", "2루타", "3루타", "홈런", "볼넷", "사구", "희생타 등"],
  resultFilters: { ball: "볼·사구", called: "루킹 스트라이크", whiff: "헛스윙", foul: "파울", out: "인플레이 아웃", hit: "안타", hr: "홈런" } as Record<string, string>,
  countStates: { first: "초구", ahead: "투수 유리", even: "동률", behind: "타자 유리", two: "2스트라이크" } as Record<string, string>,
  shapes: { dot: "볼·스트라이크·파울", square: "아웃", triangle: "1루타", diamond: "2·3루타", star: "홈런" },

  methodology: {
    summary: "구위 점수는 어떻게 매기나",
    s1: "먼저 타구의 속도·발사각·방향과 어택 앵글로 그 타구가 아웃, 1루타, 2·3루타, 홈런이 될 확률을 계산한다 (랜덤 포레스트).",
    s2: "그 확률을 0~1 사이의 타구 질 점수로 바꾼다. 헛스윙은 0점이다. 파울과 지켜본 공(볼, 루킹 스트라이크)은 학습 타깃에 넣지 않았다.",
    s3a: "공의 측정값만으로 그 타구 질 점수를 예측한다 (LightGBM). 구속, 무브먼트, 릴리스 위치, 익스텐션, 회전, 팔 각도, 주 패스트볼과의 차이, 진입각(HAVAA)을 쓰고, 투구 위치가 그대로 드러나는 궤적 초기값은 뺐다.",
    s3aHof:
      "같은 측정값으로 타구 질 점수를 예측한다 (HOF-Net-R). 변수끼리의 상호작용을 학습하는 신경망이고, 헛스윙처럼 0점이 많은 분포를 따로 모델링한다. 궤적 초기값은 뺐다.",
    s3aChin:
      "같은 측정값으로 타구 질 점수를 예측한다 (CHIN). 요인 하나씩의 효과와 요인 2~3개 조합의 효과를 더하는 해석형 신경망이고, 헛스윙(0점)이 될 확률과 맞았을 때의 타구 질을 따로 예측해 곱한다. 궤적 초기값은 뺐다.",
    s3b: "코스, 카운트, 상대 타자, 구종 이름은 보지 않는다.",
    s3c: "같은 공이면 어디로 던져도 구위는 같다.",
    s4: "예측값을 스카우팅 척도인 20~80으로 바꾼다. 50이 2025 학습 데이터의 중앙값 투구이고 10점이 표준편차 1개다.",
    s5: "존에서 크게 벗어난 볼과 몸에 맞는 공은 점수를 매기지 않고 위치만 보여 준다.",
    note: "데이터는 Statcast다. 학습과 리그 기준값에는 정규시즌 투구만 썼고, 시범경기와 포스트시즌도 같은 모델로 점수를 매겼다. 존 높이는 타자마다 다른 스트라이크존을 1.5~3.5ft로 맞춰 그렸고, 외야 펜스는 330~400ft로 근사했다.",
  },

  seasonNotice: {
    base: (a: string, b: string, end: string, pitchers: number, pitches: number) =>
      `정규시즌 ${a} ~ ${b} · 기준일 ${end} · 투수 ${n(pitchers)}명 · ${n(pitches)}구`,
    oos: (train: number) => `· ${train} 시즌으로 학습한 모델 (이 시즌은 학습에 쓰지 않음)`,
    train: (valid: string | null) => `· 모델 학습에 쓴 시즌 (${valid} 이후는 검증용)`,
  },

  header: {
    season: "시즌",
    seasonAria: "시즌 선택",
    oosTag: " · 학습 외",
    trainTag: " · 학습",
    gameType: "경기 유형",
    pickPitcher: "투수",
    tabsAria: "투수 하위 페이지",
    tabs: { pitcher: "분석", games: "경기", explain: "점수 근거", "explain/pitch-types": "구종별", "explain/bands": "점수대별", "explain/pitch": "투구 1개" } as Record<string, string>,
    explainGroup: "점수 근거",
  },

  search: {
    modeAria: "검색 방식",
    byName: "이름",
    byTeam: "구단",
    loading: "불러오는 중…",
    nameAria: "투수 이름",
    placeholder: "투수 이름 (예: Skenes, deGrom)",
    none: "결과 없음",
    resultMeta: (pitches: number, s: string) => `${n(pitches)}구 · 구위 ${s}`,
    league: "리그",
    pickLeague: "리그",
    al: "아메리칸리그 (AL)",
    nl: "내셔널리그 (NL)",
    team: "구단",
    pickTeam: "구단",
    leagueFirst: "리그 먼저",
    player: "선수",
    pickPlayer: (x: number) => `선수 (${n(x)}명, 투구 수 순)`,
    teamFirst: "구단 먼저",
    rosterItem: (name: string, pitches: number, s: string, traded: boolean) => `${name} · ${n(pitches)}구 · 구위 ${s}${traded ? " · 이적" : ""}`,
  },

  home: {
    tagline: "구속·무브먼트·릴리스만 보고 매긴 MLB 투구별 구위 점수. 50이 2025 중앙값이고 20~80 척도로 나타낸다.",
    eyebrow: "",
    heroTitle: "Stuff Lab",
    researchTag: "연구",
    researchTitle: "같은 구위, 다른 승부 : 헛스윙 구위와 타구 억제 구위",
    researchSub: "방법, 검증, 2026 시즌 결과를 한 글에 정리했다",
    highlights: "하이라이트",
    highlightsAria: "하이라이트 종류",
    tabs: { imp: "승부처 경기", stuff: "구위 상위 경기", pa: "승부처 타석" } as Record<string, string>,
    explore: "페이지",
    cards: {
      pitcher: "투구 위치, 타구 분포, 구종별 구위와 시즌 기록",
      games: "경기와 타석마다 던진 공, 승부처",
      explain: "어떤 요소가 구위 점수를 올리고 깎았는지",
    },
    loading: "불러오는 중…",
    leaders: (gt: string) => `구위 상위 10명 · ${gt}`,
    leadersSub: (min: number) => `${n(min)}구 이상 던진 투수의 평균 구위`,
    ptLeaders: (gt: string) => `구종별 구위 Top 5 · ${gt}`,
    ptLeadersSub: (min: number) => `구종별로 평균 구위가 가장 높은 5명 (그 구종을 ${n(min)}구 이상 던진 투수)`,
    ptAvg: (v: string) => `리그 평균 ${v}`,
    buckets: "구위 구간별 결과",
    bucketsSub: "구위 점수가 높은 공일수록 실제로 헛스윙이 많고 안타가 적었는지, 리그 전체 투구로 확인한다",
    impGames: "승부처 경기",
    impGamesSub: "승리 확률을 크게 흔든 등판 (타석별 WPA 변화량 합, 포스트시즌 가중)",
    stuffGames: "구위 상위 경기",
    stuffGamesSub: "40구 이상 던진 등판 가운데 평균 구위가 높은 경기",
    impPas: "승부처 타석",
    impPasSub: "승리 확률을 가장 크게 바꾼 타석. + 는 투수가 막아 낸 타석, − 는 내준 타석이다",
    removed: "투수 교체",
    leverage: "중요도",
    gameMeta: (score: string, ip: string, pitches: number) => `${score} · ${ip}이닝 ${n(pitches)}구`,
    tiles: {
      pitches: (gt: string) => `${gt} 투구`,
      pitchersGames: "투수 / 경기",
    },
    th: { stuff: "구위", pitches: "투구" },
  },

  pitcherPage: {
    title: "투수",
    info: (season: number | null, pitches: number) => `${season} · ${n(pitches)}구`,
    idle: "",
    loading: (name: string) => `${name} 불러오는 중…`,
    nonRegular: "리그와 비교하는 값(백분위, 리그 평균, 구간별 결과)은 정규시즌 기준이다.",
    loc: "투구 위치",
    locSub: "포수 뒤에서 본 투구 위치. 빨강일수록 구위가 높고 파랑일수록 낮으며, 모양은 결과를 뜻한다.",
    spray: "타구 분포",
    spraySub: "인플레이된 타구가 떨어진 곳. 색과 모양이 결과를 뜻한다.",
    summary: "요약",
    summarySub: "위 필터에 맞는 투구 기준",
    notes: "스카우팅 노트",
    notesSub: "기록에서 눈에 띄는 점을 정해진 기준으로 골랐다",
    arsenal: "구종",
    arsenalSub: "",
    dist: "구종별 구위 분포",
    distSub: "구종마다 구위 점수가 어디에 몰려 있는지. 회색은 리그 같은 구종이다.",
    zone: "코스별",
    zoneSub: "스트라이크존 9칸과 존 바깥 4칸",
    bucket: "구위 구간별 결과",
    bucketSub: "구위 점수대별 결과를 리그와 비교한다",
    countMix: "카운트별 구종",
    countMixSub: "볼카운트 상황마다 어떤 구종을 얼마나 던졌는지",
    trend: "구위 추이",
    trendSub: "달마다, 그리고 경기 안에서 투구 수가 늘어날 때 구위가 어떻게 변했는지",
    platoon: "좌우 스플릿",
    platoonSub: "",
    board: (season: number, gt: string) => `${season} 구위 순위 · ${gt}`,
    boardMissing: "선택한 투수의 이 시즌 기록 없음",
    boardSub: "백분위는 정규시즌 투수 기준",
    minPitches: "최소 투구",
    boardSmall: (gt: string, min: number) => `${gt}는 표본이 적어 ${n(min)}구 이상만 순위에 넣었다`,
    top: (p: number) => `상위 ${p}%`,
    boardCols: ["투수", "구단", "투구", "평균 구위", "퍼센타일"],
    otherPitcher: "투수 검색",
  },

  tiles: {
    stuff: "평균 구위",
    stuffSub: (p: number) => `리그 상위 ${p}%`,
    pitchesPa: "투구 / 타석",
    pitchesPaSub: (pa: number, k: number, bb: number) => `${n(pa)}타석 · K ${k} · BB ${bb}`,
    lg: (v: string) => `리그 ${v}`,
    chaseZoneSub: "존 밖 스윙률 / 존 안 투구율",
  },
  noteTone: { good: "강점", bad: "약점", info: "참고" },

  arsenal: {
    pitch: "구종",
    n: "투구",
    usage: "구사율",
    velo: "구속",
    veloTitle: "평균 구속 (mph)",
    ivbTitle: "수직 무브먼트 (in, 중력 제외)",
    hbTitle: "수평 무브먼트 (in, 포수 시점 + = 1루 쪽)",
    spin: "회전",
    stuff: "구위",
    stuffTitle: "평균 구위 (20–80)",
    pctl: "리그 %ile",
    pctlTitle: "리그 같은 구종(50구 이상 투수) 대비 퍼센타일",
    xwobaconTitle: "인플레이 타구 xwOBA",
    foot: (min: number) => `%ile은 같은 구종을 ${n(min)}구 이상 던진 투수들과 비교한 백분위다. 20구 미만 구종은 흐리게 표시했다.`,
    simLink: (pt: string) => `${pt} 구위 시뮬레이터`,
    similarLink: (pt: string) => `${pt}와 비슷한 공`,
  },

  similar: {
    title: "비슷한 공 찾기",
    sub: "고른 공과 가장 닮은 다른 투수의 공을 찾는다. 정규시즌에 100구 이상 던진 구종만 대상이다.",
    pickPlaceholder: "투수 이름",
    pitch: "구종",
    idle: "아직 고른 공이 없다",
    idleBody: "투수와 구종을 고르면 그 공과 가장 비슷한 다른 투수의 공 10개가 나온다.",
    space: "무엇이 비슷한가",
    spaceModel: "결과가 비슷한 공",
    spaceInput: "궤적이 비슷한 공",
    spaceModelDef: "구위 모델이 비슷하게 평가하는 공. 헛스윙이나 타구 결과가 닮은 공끼리 묶인다.",
    spaceInputDef: "구속, 무브먼트, 릴리스, 회전, 주 패스트볼과의 차이 같은 측정값이 가까운 공.",
    query: "기준 구종",
    results: "가장 비슷한 공 10개",
    resultsSub: (asOf: string, total: number) => `${asOf}까지 정규시즌 구종 ${n(total)}개 가운데 찾았다. 같은 투수의 다른 구종은 뺐다.`,
    cols: ["#", "투수", "구종", "닮은 정도", "평균 구위", "헛스윙률", "가장 다른 점 3가지"],
    diffNote: "가장 다른 점은 고른 공과 비교해 차이가 가장 큰 측정값 3개다 (표준편차 단위, 좌투수는 우투 기준으로 뒤집은 값).",
    searchThis: "이 공으로 다시 찾기",
    openSim: "시뮬레이터에서 열기",
    notInIndex: (name: string, pt: string) => `${name}의 ${pt}는 정규시즌 100구 미만이라 찾기 대상에서 빠졌다`,
    handDiff: "투구손 다름",
    noData: "이 시즌은 비슷한 공 데이터가 아직 없다",
    loading: "불러오는 중…",
    whiff: (v: string) => `헛스윙률 ${v}`,
  },

  pattern: {
    title: "볼배합",
    sub: "무엇을, 언제, 누구에게 던지는지 본다. 공의 위력(구위)이 아니라 공을 고르는 습관을 다룬다.",
    pickPlaceholder: "투수 이름 검색",
    idle: "투수별 볼배합",
    idleBody: "투수를 고르면 배합 스타일, 주자와 타자에 따른 배합 변화, 배합이 닮은 투수와 그 성적이 나온다.",
    noData: "이 시즌은 볼배합 데이터가 아직 없다",
    loading: "불러오는 중…",
    notIn: (name: string) => `${name}: 정규시즌 300구·3경기 이상 던진 투수만 다룬다`,
    games: (g: number) => `${n(g)}경기`,
    types: (k: number) => `주 구종 ${k}개`,
    read: {
      title: "다음 공 예측도",
      sub: "앞서 던진 공들로 다음 구종을 맞히기 쉬운 정도. 구종 수가 비슷한 투수끼리 비교했다.",
      levels: ["잘 안 읽힘", "덜 읽히는 편", "보통", "읽히는 편", "잘 읽힘"],
      low: "덜 읽힘",
      high: "잘 읽힘",
      pctl: (p: number) => `리그 ${p}번째 백분위`,
      note: "좋고 나쁨이 아니라 스타일 차이다. 다음 공이 읽혀도 위력으로 이기는 투수가 많다.",
    },
    style: {
      title: "배합 스타일",
      labels: { fb: "직구 계열 비율", zone: "존 투구율", fps: "초구 스트라이크", chase: "체이스 유도", whiff: "헛스윙률" } as Record<string, string>,
      hints: {
        fb: "포심, 싱커, 커터의 비율",
        zone: "스트라이크 존 안으로 들어간 공의 비율",
        fps: "타석 첫 공이 볼이 아니었던 비율",
        chase: "존 밖 공에 타자가 방망이를 낸 비율",
        whiff: "스윙 가운데 헛스윙 비율",
      } as Record<string, string>,
      pctl: (p: number) => `리그 ${p}%ile`,
      lgMed: (v: string) => `리그 중앙값 ${v}`,
      tags: {
        fbHi: "직구 위주",
        fbLo: "변화구 위주",
        zoneHi: "존 안에서 승부",
        zoneLo: "존 밖으로 유인",
        fpsHi: "초구부터 스트라이크",
        fpsLo: "초구는 신중하게",
        chaseHi: "체이스를 잘 끌어냄",
        whiffHi: "헛스윙을 많이 뺏음",
        whiffLo: "맞혀 잡는 편",
      } as Record<string, string>,
      putaway: (pt: string, k: string) => `결정구 ${pt} (삼진의 ${k})`,
      putawayWh: (w: string) => `2스트라이크 헛스윙률 ${w}`,
    },
    splits: {
      title: "상황별 배합",
      sub: "주자, 타자, 카운트에 따라 구종 비율과 결과가 어떻게 달라지는지 비교한다. 정규시즌 투구만 셌다.",
      tabs: { runners: "주자", hand: "타자 손", tto: "타순 바퀴", btype: "타자 유형", count: "볼카운트" } as Record<string, string>,
      rows: {
        all: "전체",
        empty: "주자 없음",
        on: "주자 있음",
        risp: "득점권",
        rhb: "우타자",
        lhb: "좌타자",
        t1: "첫 번째 대결",
        t2: "두 번째 대결",
        t3: "세 번째 이후",
        agg: "적극형 타자",
        mid: "보통 타자",
        pat: "신중형 타자",
      } as Record<string, string>,
      cols: { mix: "구종 비율", n: "투구", zone: "존", fps: "초구 S", whiff: "헛스윙", xw: "피xwOBA" },
      small: "표본 적음",
      loading: "투구 기록 불러오는 중…",
      error: "투구 기록을 불러오지 못했다",
      none: "기준보다 크게 달라지는 점이 없다 (구종 비율 5%p, 피xwOBA 40포인트 기준)",
      changeMix: (sit: string, pt: string, a: string, b: string, base: string, up: boolean) =>
        `${sit}에는 ${pt} 비율이 ${b}로 ${base}(${a})보다 ${up ? "높다" : "낮다"}.`,
      changeZone: (sit: string, a: string, b: string, base: string, up: boolean) =>
        `${sit}에는 존 투구율이 ${b}로 ${base}(${a})보다 ${up ? "높다" : "낮다"}.`,
      changeXw: (sit: string, a: string, b: string, base: string, up: boolean) =>
        `${sit}에는 피xwOBA가 ${b}로 ${base}(${a})보다 ${up ? "높다" : "낮다"}.`,
      notes: {
        runners: "득점권은 2루나 3루에 주자가 있는 경우다. 주자 있음에 함께 들어간다.",
        hand: "",
        tto: "같은 경기에서 같은 타자를 몇 번째 만났는지로 나눴다.",
        btype: "타자 유형은 직전 시즌 존 밖 공에 방망이를 낸 비율(체이스율)로 리그 타자를 세 그룹으로 나눈 것이다. 직전 시즌 기록이 없는 타자는 빠진다.",
        count: "투수 유리는 스트라이크가 볼보다 많은 카운트, 타자 유리는 볼이 더 많은 카운트다. 변화 문장은 전체 대비로 쓴다.",
      } as Record<string, string>,
      xwNote: "피xwOBA는 타구 속도와 발사각으로 계산한 기대 실점 지표다. 삼진과 볼넷도 포함하며, 타석 수가 적으면 크게 흔들린다.",
      paN: (x: number) => `${n(x)}타석`,
    },
    similar: "배합이 닮은 투수",
    similarSub: "구종 순서, 코스, 카운트별 선택이 비슷한 투수 10명과 그들의 정규시즌 성적이다. 구속이나 구위는 보지 않는다.",
    simMe: "기준",
    simPct: (p: number) => `닮은 정도 ${p}`,
    simStats: { ip: "이닝", era: "ERA", fip: "FIP", k: "K%", bb: "BB%" },
    simStuff: "구위",
    simNoStats: "공식 기록 없음",
    simCommon: (pts: string) => `${pts} 중심`,
    simClose: (label: string) => `${label} 비슷`,
    simOpen: "이 투수로 보기",
    stuffLink: "구위가 비슷한 구종 보기",
    rank: {
      title: "리그 순위",
      sub: "정규시즌 300구, 3경기 이상 던진 투수 가운데 상위 10명이다. 이름을 누르면 그 투수의 볼배합으로 넘어간다.",
      hard: "다음 공이 가장 안 읽히는 투수",
      easy: "다음 공이 가장 잘 읽히는 투수",
      fbHi: "직구 비율이 가장 높은 투수",
      fbLo: "변화구 비율이 가장 높은 투수",
      chase: "체이스를 가장 많이 끌어낸 투수",
      fps: "초구 스트라이크가 가장 많은 투수",
    } as Record<string, string>,
    timeline: "경기별 배합 변화",
    timelineSub: "그날의 배합이 시즌 평소 모습과 얼마나 같았는지. 아래로 내려간 경기일수록 평소와 다르게 던졌다.",
    tlHigh: "평소대로",
    tlLow: "평소와 다름",
    tlTip: (n: number) => `${n}구 던진 경기`,
    tlNote: "불펜 등판처럼 공이 적은 경기는 값이 크게 흔들린다. 10구 이상 던진 경기만 표시했다.",
    setup: "자주 쓰는 공 순서",
    setupSub: "한 타석 안에서 이어 던진 2~3구 가운데, 이 투수의 구종 비율만으로 예상되는 것보다 자주 나온 순서 (30번 이상).",
    setupCols: ["순서", "횟수", "예상보다"],
    times: (x: number) => `${x.toFixed(1)}배`,
    setupNone: "예상보다 눈에 띄게 자주 나온 순서가 없다 (30번 이상 기준)",
    after: "타자 반응에 따른 다음 공",
    afterSub: "직전 공에 타자가 어떻게 반응했는지에 따라 다음 공이 달라지는지 본다. 같은 타석 안에서만 셌다.",
    afterCols: ["", "이 투수", "리그 평균"],
    afterRows: ["헛스윙을 뺏은 뒤 같은 구종을 또 던짐", "평소 같은 구종을 연달아 던지는 비율", "유인구를 참아 낸 뒤 존 안으로 던짐", "평소 존 안으로 던지는 비율"],
    afterN: (w: number, tk: number) => `헛스윙 뒤 ${n(w)}구, 유인구를 참아 낸 뒤 ${n(tk)}구를 셌다`,
    leagueSetup: "리그 전체: 헛스윙이 잦았던 3구 순서",
    leagueSetupSub: "세 번째 공의 헛스윙률이 같은 구종·같은 카운트 평균보다 얼마나 높았는지. 함께 나타난 관계일 뿐, 이 순서가 헛스윙을 만든다는 뜻은 아니다.",
    leagueCols: ["순서", "스윙", "헛스윙률", "평균보다"],
    // 병합 구종(SW 등) + 투수 파일의 원래 구종 코드
    pt: {
      FF: "포심", SI: "싱커", FC: "커터", SL: "슬라이더", SW: "스위퍼", ST: "스위퍼", SV: "슬러브", CU: "커브", KC: "너클커브", CS: "슬로 커브",
      CH: "체인지업", SC: "스크루볼", FS: "스플리터", FO: "포크볼", KN: "너클볼", EP: "이퍼스", FA: "기타", OT: "기타",
    } as Record<string, string>,
    method: {
      summary: "계산 방법",
      words: "공 하나를 '구종 × 코스(13칸) × 본인 평균 대비 구속 3단계'로 나눈 단어로, 한 경기를 그 단어로 쓴 글로 본다. 좌투수는 좌우를 뒤집어 우투 기준으로 맞췄다.",
      similar: "배합이 닮은 투수 : doc2vec(PV-DBOW)으로 경기마다 배합 벡터를 만들고 시즌 평균끼리 코사인 유사도를 쟀다. 닮은 정도는 이 코사인 값에 100을 곱한 것이다.",
      style: "배합 스타일 : 리그 백분위는 같은 페이지에 나오는 투수 전체 기준이다. 태그는 백분위 상위·하위 30%(초구 신중은 하위 20%, 맞혀 잡는 편은 하위 25%)일 때 붙는다. 결정구는 삼진을 가장 많이 잡은 구종이다.",
      splits: "상황별 배합 : 표본이 100구 미만인 행은 흐리게 표시했다. 변화 문장은 두 상황 모두 150구 이상일 때, 구종 비율·존 투구율은 5%p 이상, 피xwOBA는 두 상황 모두 80타석 이상에 40포인트 이상 차이일 때만 쓴다.",
      timeline: "경기별 배합 변화 : 다음 공을 예측하는 작은 Transformer의 경기 평균 은닉 벡터와 시즌 평균 사이의 코사인 유사도.",
      read: (raw: string, rawMed: string, flow: string, flowMed: string) =>
        `다음 공 예측도 : Transformer의 다음 구종 퍼플렉시티를 같은 카운트의 리그 기대값으로 나눈 값(이 투수 ${raw}, 리그 중앙값 ${rawMed})은 구종 수에 크게 좌우된다. 그래서 구종 비율만 알 때의 예측 난이도로 회귀한 잔차(이 투수 ${flow}, 리그 중앙값 ${flowMed}, 낮을수록 잘 읽힘)를 백분위로 바꿨다.`,
      data: (train: string, at: string, asOf: string) =>
        `${asOf} 기준. 모델은 ${train} 정규시즌으로 학습했다 (${at}). 볼배합에는 포수와 벤치의 선택도 함께 들어 있다.`,
    },
  },

  sim: {
    title: "구위 시뮬레이터",
    sub: "구속이나 무브먼트를 바꾼 가상의 공이 몇 점을 받는지 바로 계산한다.",
    start: "시작점",
    srcLeague: "리그 중앙값",
    srcPitcher: "투수 평균",
    pitchType: "구종",
    pitcherPlaceholder: "투수 이름",
    noPitcherType: (name: string, pt: string) => `${name}의 ${pt}는 정규시즌 100구 미만이라 리그 중앙값에서 시작한다`,
    hand: "투구손",
    reset: "시작점으로",
    asOf: (d: string) => `${d} 기준 · 정규시즌`,
    startN: (x: number) => `${n(x)}구 평균`,
    startLeague: (pt: string, x: number) => `리그 ${pt} ${n(x)}구 중앙값`,
    inputs: "입력",
    inputsSub: "슬라이더 범위는 리그 같은 구종의 1~99% 구간이다. 좌투수 값은 우투 기준으로 뒤집었다.",
    fb: "주 패스트볼",
    fbSub: "체인지업 등의 구속·무브먼트 차이를 재는 기준",
    primary: "이 공이 주 패스트볼 (차이 0)",
    outOfRange: "학습 분포 밖",
    result: "구위",
    resultSub: "50이 2025 학습 데이터 중앙값, 10점이 표준편차 1개",
    delta: "시작점 대비",
    pctl: (pt: string) => `리그 ${pt} 투수 평균 대비 %ile`,
    otherHand: (h: string) => `${h}로 던지면`,
    derived: "계산된 차이",
    curve: "값에 따른 점수 변화",
    curveSub: "고른 값 하나만 바꾸고 나머지는 그대로 둘 때 점수가 어떻게 달라지는지",
    curveVar: "변수",
    curveNote:
      "값끼리 함께 움직이는 관계는 반영하지 않는다. 예를 들어 릴리스 높이만 바꾸면 진입각은 그대로라, 실제로는 나오기 어려운 조합에서 점수가 크게 움직일 수 있다.",
    current: "현재",
    startMark: "시작점",
    why: "실제 투구의 점수 근거 보기",
    whyNote: "어떤 요소가 점수를 올리고 깎았는지는 실제 투구에 한해 점수 근거 페이지에서 볼 수 있다.",
    loading: "모델 불러오는 중…",
    noStarts: "이 시즌은 시뮬레이터 데이터가 아직 없다",
    similarTitle: "비슷한 실제 구종",
    similarSub: "지금 만든 공과 결과가 가장 비슷한 실제 투수의 구종 5개",
    similarMore: "비슷한 공 찾기에서 더 보기",
    feats: {
      release_speed: "구속",
      pfx_z: "수직 무브먼트(IVB)",
      pfx_x: "수평 무브먼트",
      release_spin_rate: "회전수",
      spin_axis: "회전축",
      vaa_aa: "HAVAA(높이 보정 VAA)",
      release_extension: "익스텐션",
      release_pos_z: "릴리스 높이",
      release_pos_x: "릴리스 좌우",
      arm_angle: "팔 각도",
      velo_diff: "구속 차",
      hb_diff: "수평 무브먼트 차",
      ivb_diff: "수직 무브먼트 차",
      fb_velo: "구속",
      fb_hb: "수평 무브먼트",
      fb_ivb: "수직 무브먼트",
    } as Record<string, string>,
  },

  notes: {
    few: "투구 30구 미만",
    rank: (p: number) => (p >= 50 ? `상위 ${100 - p}%` : `하위 ${p}%`),
    overall: (s: string, min: number, rank: string) => `평균 구위 ${s} · 리그 투수(${n(min)}구 이상) ${rank}`,
    smallSample: " · 표본 적음",
    pitchName: (name: string, pt: string) => `${name}(${pt})`,
    best: (nm: string, s: string, rank: string, whiff: string, usage: string) => `최고 구종 ${nm} : 구위 ${s} (같은 구종 ${rank}) · Whiff ${whiff} · 구사율 ${usage}`,
    bestMore: "",
    worst: (nm: string, rank: string, ba: string, xc: string) => `최저 구종 ${nm} : 같은 구종 ${rank} · 피안타율 ${ba} · xwOBAcon ${xc}`,
    worstUsage: (usage: string) => ` · 구사율 ${usage}`,
    zones: ["상단 3루 쪽", "상단 가운데", "상단 1루 쪽", "중단 3루 쪽", "한가운데", "중단 1루 쪽", "하단 3루 쪽", "하단 가운데", "하단 1루 쪽"],
    hot: (zone: string, ba: string, h: number, ab: number) => `피안타 집중 코스 ${zone} : 피안타율 ${ba} (${h}/${ab})`,
    whiffZone: (zone: string, w: string, sw: number) => `존 안 헛스윙 최다 코스 ${zone} : Whiff ${w} (스윙 ${sw})`,
    chase: (c: string, z: string) => `Chase ${c} · Zone ${z}`,
    platoonWeak: (lefties: boolean, l: string, r: string) => `${lefties ? "좌타" : "우타"} 상대 약세 : 피xwOBA 좌 ${l} / 우 ${r}`,
    platoonEven: (l: string, r: string) => `좌우 차이 작음 : 피xwOBA 좌 ${l} / 우 ${r}`,
    twoStrike: (name: string, usage: string, w: string, s: string) => `2스트라이크 결정구 ${name} : 구사율 ${usage} · Whiff ${w} · 구위 ${s}`,
    fatigue: (pt: string, e: string, l: string, d: string, dv: string) => `${pt} 구위 1–25구 ${e} → 76구 이후 ${l} (${d}) · 구속 ${dv} mph`,
    fatigueMore: "",
    trend: (m1: number, a: string, m2: number, b: string, up: boolean) => `월별 평균 구위 ${m1}월 ${a} → ${m2}월 ${b} (${up ? "상승" : "하락"})`,
  },

  filters: {
    pitch: "구종",
    result: "결과",
    situation: "상황",
    more: "기타",
    hand: { all: "전체 타자", L: "vs 좌타", R: "vs 우타" } as Record<string, string>,
    stuff: "구위",
    stuffMin: "구위 최소",
    stuffMax: "구위 최대",
    validTitle: "모델 학습에 쓰지 않은 기간",
    validOnly: (d: string) => `검증 기간 (${d}~)`,
    shown: (a: number, b: number) => `${n(a)} / ${n(b)}구`,
    reset: "초기화",
    moreBtn: (k: number) => (k ? `필터 · ${k}` : "필터"),
    lessBtn: "접기",
  },

  band: {
    label: "구위 구간",
    noneTitle: "존에서 크게 벗어난 볼·사구 (점수 없음)",
    ghost: "나머지 흐리게",
    note: "투구 위치·타구 분포에만 적용",
  },

  zone: {
    left: "← 3루 쪽",
    right: "1루 쪽 →",
    aria: (x: number) => `포수 시점 투구 위치 ${n(x)}구, 색 = 구위`,
    hint: "산출 근거 보기",
    stuffNone: "구위 -",
    hbp: "사구",
    waste: "존에서 크게 벗어난 볼",
    unscoredSuffix: " · 점수 없음",
    tipLine: (date: string, inn: number, b: number, k: number, lhb: boolean) => `${date} · ${inn}회 · ${b}-${k} · ${lhb ? "좌타" : "우타"}`,
    movement: "무브먼트",
    spin: "회전수",
    batted: "타구",
    inGame: "경기 내",
    gamePitch: (gp: number) => `${gp}번째 투구`,
    legendUnscored: "점수 없음 (존 밖 볼·사구)",
    shapesAria: "마커 모양",
  },

  spray: {
    aria: (x: number) => `인플레이 타구 분포 ${n(x)}개`,
    left: "← 3루 쪽 (좌익)",
    right: "(우익) 1루 쪽 →",
    legendAria: "타구 결과 범례",
    count: (x: number, missing: number) => `타구 ${n(x)}개${missing ? ` (좌표 없음 ${missing})` : ""}`,
    rows: ["타구 수", "평균 타구 속도", "하드히트% (95mph+)", "인플레이 안타율", "당겨침 / 센터 / 밀어침", "땅볼 / 라인드라이브 / 뜬공 / 팝업"],
    head: "인플레이 타구",
    selected: "선택 구간",
    value: "값",
  },

  charts: {
    distAria: "구종별 구위 분포",
    distMe: "이 투수 (25–75%, 선 5–95%)",
    distLg: "리그 같은 구종 (25–75%)",
    median: "중앙값",
    distHover: (pt: string, x: number, m: string, lm: string, mean: string, q1: string, q3: string) =>
      `${pt} ${n(x)}구 · 중앙값 ${m} (리그 ${lm}) · 평균 ${mean} · 25–75% ${q1}–${q3}`,
    zoneMetrics: { stuff: "평균 구위", usage: "투구 비중", whiff: "Whiff%", ba: "피안타율" } as Record<string, string>,
    zoneMetricAria: "히트맵 지표",
    zoneAria: (m: string) => `코스별 ${m}`,
    swings: (x: number) => `스윙 ${x}`,
    zoneRight: "1루 쪽 → (포수 시점)",
    zoneHover: (inZone: boolean, z: number, x: number, s: string, w: string, ba: string, h: number, ab: number) =>
      `${inZone ? `존 ${z}` : "존 밖"} · ${n(x)}구 · 구위 ${s} · Whiff ${w} · 피안타율 ${ba} (${h}/${ab})`,
    zoneIdle: "회색 칸 = 표본 부족",
    bucketMetricAria: "구간 지표",
    me: "이 투수",
    bucketFoot: "아래 숫자 = 구간별 투구 비중. 타석 종료 투구 기준, 10타수 미만 구간은 비움.",
    countAria: "카운트 상황별 구종 비율",
    countHover: (label: string, pt: string, share: string, s: string) => `${label} · ${pt} ${share} · 구위 ${s}`,
    trendAria: "추이 기준",
    byMonth: "월별",
    byPitchCount: "경기 내 투구 수",
    trendMonth: "월별 구종 평균 구위 (월 15구 이상)",
    trendFatigue: "경기 내 투구 수 구간별 구종 평균 구위 (15구 이상)",
    vsL: "vs 좌타",
    vsR: "vs 우타",
    total: "전체",
    paCount: (x: number) => `(${n(x)}타석)`,
    platoonHead: ["구사율", "구위", "Whiff", "피안타율"],
    empty: "표본 부족",
  },

  stats: {
    title: "시즌 기록",
    none: "이 시즌 공식 기록 없음",
    noFile: "공식 기록 없음 (MLB Stats API 조회 실패)",
    sub: (asOf: string) => `${asOf} 기준 · MLB Stats API`,
    cells: ["경기 (선발)", "승-패", "세이브 / 홀드", "이닝", "ERA", "FIP", "WHIP", "피안타율", "탈삼진 (K%)", "볼넷 (BB%)", "피홈런", "K/9 · BB/9"],
    fipTitle: "리그 평균 ERA에 맞춘 상수",
  },

  games: {
    title: "경기·타석",
    info: (season: number | null, games: number | null) => `${season}${games !== null ? ` · ${n(games)}경기` : ""}`,
    idle: "",
    loading: (name: string) => `${name} 불러오는 중…`,
    pick: "선택한 경기 없음",
    pickBody: "",
    firstRec: "승부처 1위 경기 열기",
    gameDist: "투구 분포",
    gameDistSub: "빨강일수록 구위가 높은 공",
    seq: "투구 순서별 구위",
    seqSub: "던진 순서대로 본 구위. 색은 구종, 점선은 이닝이 바뀐 지점이다.",
    pickerTitle: "경기·타석",
    modeAria: "선택 방식",
    rec: "추천",
    manual: "전체 경기",
    impGames: "승부처 경기",
    impGamesNote: (d: number, w: number, s: number) => `타석별 |WPA| 합 × 가중치 (포스트시즌 ${d}, 월드시리즈 ${w}, 시범경기 ${s})`,
    impGameSub: (score: string, ip: string, pitches: number, wpa: string) => `${score} · ${ip}이닝 ${n(pitches)}구 · WPA ${wpa}`,
    leverage: "중요도",
    impPas: "승부처 타석",
    impPasNote: "|WPA| 상위 (+ 막음, − 내줌)",
    paMain: (date: string, batter: string, res: string) => `${date} vs ${batter} · ${res}`,
    stuffGames: "구위 상·하위 경기",
    stuffGamesNote: (min: number) => `등판 평균 구위 · ${min}구 이상`,
    best: "최고",
    worst: "최저",
    stuffGameSub: (pitches: number, p60: string, score: string) => `${n(pitches)}구 · 60+ ${p60}% · ${score}`,
    stuffPas: "구위 상위 타석",
    stuffPasNote: (min: number) => `타석 평균 구위 · ${min}구 이상`,
    stuffPaSub: (pitches: number, max: string, sit: string) => `${n(pitches)}구 · 최고 ${max} · ${sit}`,
    searchPh: "날짜(2026-06) 또는 상대(LAD)",
    searchAria: "경기 찾기",
    starter: "선발",
    reliever: "구원",
    ipPitches: (ip: string, pitches: number) => `${ip}이닝 ${n(pitches)}구`,
    manualFoot: (x: number) => `${n(x)}경기 · 오른쪽 숫자 = 평균 구위`,
    summaryCells: ["결과", "역할", "이닝 (추정)", "투구", "피안타 / 실점", "K / BB / HR", "평균 구위", "60+ 비율", "WPA", "중요도"],
    summarySub: "이 투수가 던진 공의 기록으로 집계했다. WPA는 투수 쪽 승리 확률 변화다.",
    paList: "타석",
    paListSub: "",
    paHead: ["이닝", "상황", "타자", "결과", "투구", "평균 구위", "WPA"],
    outsRunners: (o: number | null, runners: string) => `${o ?? "-"}사 ${runners}`,
    paView: (batter: string, lhb: boolean) => `vs ${batter} (${lhb ? "좌타" : "우타"})`,
    paViewSub: (sit: string, res: string, wpa: string) => `${sit} · ${res} · WPA ${wpa}`,
    back: "경기 전체",
    pitchHead: ["#", "카운트", "구종", "구속", "구위", "결과"],
    why: "근거",
    paFoot: "숫자는 타석 안에서 던진 순서이고, 회색 점은 같은 경기의 다른 공이다.",
    seqEmpty: "투구 없음",
    seqAria: (x: number) => `경기 내 투구 ${n(x)}구의 순서별 구위`,
    seqAxis: "경기 내 투구 순서 → (빈 원 = 점수 없음)",
    seqHover: (gp: number, inn: number, pt: string, v: string) => `${gp}구째 · ${inn}회 · ${pt} ${v}mph · 구위 `,
  },

  // lib/games.ts
  game: {
    loaded: "만루",
    empty: "주자 없음",
    runners: (bases: number[]) => `${bases.join("·")}루`,
    score: (rs: number, ra: number) => `${rs > ra ? "승" : rs < ra ? "패" : "무"} ${rs}-${ra}`,
    removed: "교체 (타석 도중)",
    lead: (x: number) => (x > 0 ? `, ${x}점 앞섬` : x < 0 ? `, ${-x}점 뒤짐` : ", 동점"),
    situation: (inn: number, o: number | null, runners: string, sc: string) => `${inn}회 ${o ?? "-"}사 ${runners}${sc}`,
    innOuts: (inn: number, o: number | null) => `${inn}회 ${o ?? "-"}사`,
  },

  explain: {
    titles: { explain: "산출 근거", "explain/pitch-types": "산출 근거 · 구종별", "explain/bands": "산출 근거 · 점수대별", "explain/pitch": "산출 근거 · 투구 1개" } as Record<string, string>,
    info: (season: number | null) => `${season}`,
    idle: "",
    loading: (name: string) => `${name} 불러오는 중…`,
    sub: {
      "pitch-types": "구종별 요인 기여 · 리그 같은 구종 대비",
      bands: "60+ 투구와 40 미만 투구의 요인 비교",
      pitch: "기준 점수 → 최종 구위 분해",
    } as Record<string, string>,
    overviewNote: "여기서 고른 구종과 구위 구간은 다른 근거 페이지에도 그대로 적용된다.",
    byFactor: "요소별로 올리고 깎은 점수",
    byFactorSub: (avg: string, base: string, sum: string, x: number) => `평균 구위 ${avg} = 기준 ${base} + 요인 합 ${sum} · ${n(x)}구 · 점선 = 같은 구종 구성의 리그 평균`,
    reasons: "점수를 가장 크게 움직인 요소",
    reasonsSub: "실제 값은 리그 같은 구종 평균과 비교했다",
    ptNote: "구위 구간 선택은 구종별 표에 적용",
    ptMatrix: "구종별 요인 기여",
    ptMatrixSub: "칸 = 평균 기여(점)",
    ptDetail: (pt: string, name: string) => `${pt} ${name} 요인별 기여`,
    ptDetailSub: (avg: string, base: string, sum: string, pt: string) => `평균 구위 ${avg} = 기준 ${base} + 요인 합 ${sum} · 점선 = 리그 ${pt} 평균`,
    ptReasons: (pt: string) => `${pt} 주요 요인`,
    vsLeagueSub: "원값은 리그 같은 구종 평균 대비",
    ptEmpty: "선택한 구종 없음",
    bandMatrix: "점수대별 요인 기여",
    bandMatrixSub: "구종 선택 적용",
    bandDetail: (b: string) => `구위 ${b} 요인별 기여`,
    bandDetailSub: (x: number, avg: string, base: string, sum: string) => `${n(x)}구 · 평균 구위 ${avg} = 기준 ${base} + ${sum} · 점선 = 같은 구종 구성의 리그 평균`,
    bandReasons: (b: string) => `${b} 주요 요인`,
    bandEmpty: "선택한 점수대 없음",
    pitchNote: "구종·구위 구간 선택은 투구 목록에 적용",
    list: "투구 목록",
    listSub: "",
    process: "선택한 투구 없음",
    pickPitch: "",
    context: "상황",
    prev: "이전",
    next: "다음",
    ctxLine: (pn: number, b: number, k: number, pitch: string, v: string) => `타석 ${pn}구째 · ${b}-${k} · ${pitch} ${v}mph · `,
    paResult: (res: string, wpa: string) => ` · 타석 결과 ${res} (WPA ${wpa})`,
    samePa: "같은 타석",
    chipTitle: (pn: number, pt: string, res: string) => `${pn}구 ${pt} ${res}`,
    openPa: "타석 보기",
    noContext: "상황 정보 없음",
    processSub: (date: string, inn: number, b: number, k: number, pitch: string, res: string) => `${date} · ${inn}회 · ${b}-${k} · ${pitch} · ${res}`,
    unscored: "존에서 크게 벗어난 볼 · 점수 없음",
    noneStandout: "0.3점 넘게 움직인 요소가 없다",
    up: "올림",
    down: "깎음",
    rawHead: ["원값 (우투 기준)", "이 공", "", "차이", "관련 요인 기여"],
    lgAvg: (pt: string) => `리그 ${pt} 평균`,
    detailRef: (label: string, v: string, d: string) => `${label} ${v} (같은 구종 대비 ${d})`,
    ptSelf: (pt: string) => `${pt} 구종 평균 효과`,
    ptMix: "구종 구성 효과",
    handSelf: "좌·우투 평균 효과",
    oneLinerNone: "평균 수준",
    matrixHead: ["구분", "투구", "구위"],
    scoreTitle: (base: string, sum: string) => `기준 ${base} + 요인 합 ${sum}`,
    cellTitle: (g: string, v: string, ref: string, d: string) => `${g} ${v}점 · 리그 같은 구종 ${ref}점 (차이 ${d})`,
    cellTitleNoRef: (g: string, v: string) => `${g} ${v}점`,
    barsAria: "요인별 구위 기여 (점)",
    refTitle: (v: string) => `리그 같은 구종 평균 ${v}점`,
    orders: { best: "구위 높은 순", worst: "구위 낮은 순", date: "날짜순" } as Record<string, string>,
    sortAria: "정렬",
    more: (x: number) => `${x}구 더`,
    base: "기준",
    final: "최종 구위",
    waterfallAria: (s: string) => `구위 ${s} 산출 과정`,
    // CHIN 고유 분해 (CHIN-XAI) : 경로 · 단독/조합 · 요인 조합
    native: {
      pathTitle: "헛스윙 경로와 타구 억제 경로",
      pathSub: (w: string, c: string) => `헛스윙 확률로 움직인 점수 ${w} · 맞았을 때 타구 질로 움직인 점수 ${c} · 두 막대 합 = 요인 기여`,
      whiff: "헛스윙 경로",
      contact: "타구 억제 경로",
      mainTitle: "단독 효과와 조합 효과",
      mainSub: (m: string, i: string) => `요인 하나만의 효과 ${m} · 다른 요인과의 조합 효과 ${i} (조합 효과는 관련 요인에 똑같이 나눔)`,
      main: "단독",
      inter: "조합",
      interTitle: "점수를 움직인 요인 조합",
      interSub: "모델이 학습한 요인 2~3개의 조합 효과 · 공마다 가장 큰 3개 조합 기준 · 점선 = 같은 구종 구성의 리그 평균",
      interPitchSub: "이 공에서 가장 크게 작용한 조합 3개",
      interNone: "0.1점 넘게 움직인 조합이 없다",
      within: (g: string) => `${g} 내부`,
      rest: "기타 조합 합",
      legendAria: "범례",
      barsAria: (a: string, b: string) => `요인별 ${a}·${b} 기여 (점)`,
    },
    caveats: {
      summary: "읽는 법",
      c1a: "요인별 기여 = 모델(LightGBM)이 요인마다 더하고 뺀 점수를 구위 단위로 환산한 값. 계산 : ",
      shap: "SHAP (TreeSHAP, 정확값)",
      saabas: "Saabas (트리 분기 경로 근사)",
      saabasNote: " 정확한 SHAP 계산이 끝나면 교체. 요인 그룹 단위 SHAP 상관 0.83–0.98.",
      c1aHof: "요인별 기여 = 모델(HOF-Net-R)이 요인마다 더하고 뺀 점수를 구위 단위로 환산한 값. 계산 : ",
      shapley: "요인 그룹 Shapley (8개 요인의 256개 조합, 리그 투구 8개 배경, 정확값)",
      shapleySampled: "순열 표본 Shapley (요인 순서 4가지 근사)",
      shapleyMixed: "요인 그룹 Shapley (최근 갱신 투구 일부는 순열 표본 근사)",
      shapleyNote: " 신경망은 트리처럼 기여를 바로 나눌 수 없어, 요인을 하나씩 리그 투구 값에서 이 공의 값으로 바꿀 때의 평균 변화로 나눔.",
      c1dHof: "가 정확히 성립. 기준 점수 = 배경 리그 투구 8개의 평균 예측 구위.",
      c1aChin: "요인별 기여 = 모델(CHIN)이 직접 더한 요인별 효과와 조합 효과를 요인마다 나눠 구위 단위로 환산한 값. 계산 : ",
      lfc: "모델 고유 분해 (CHIN-XAI LFC, 정확값)",
      lfcNote: " CHIN은 예측을 요인별 효과와 요인 조합 효과의 합으로 계산하므로 근사 없이 항을 그대로 나누고, 조합 효과는 관련 요인에 똑같이 나눔.",
      c1dChin: "가 정확히 성립. 기준 점수 = 학습 기간 리그 투구 64개(예측 분포 층화)의 평균 예측 구위.",
      chin: [
        "헛스윙 경로 = 헛스윙(0점) 확률을 통해 움직인 점수, 타구 억제 경로 = 맞았을 때 타구 질을 통해 움직인 점수. 두 경로의 합 = 요인 기여.",
        "단독 = 그 요인 하나만의 효과, 조합 = 다른 요인과 함께일 때만 생기는 효과. 조합 목록은 공마다 가장 큰 3개만 저장한 값이고 나머지는 '기타'로 합침 (리그 평균은 모든 조합 기준).",
        "조합 효과는 모델이 학습한 패턴이지 물리적 원인이 아니며, 기준점(학습 배경 평균)이 바뀌면 값도 바뀜.",
      ] as string[],
      c1b: " 모든 투구에서 ",
      c1c: "기준 점수 + 요인별 기여 = 그 공의 구위",
      c1d: "가 정확히 성립. 기준 점수 = 모든 요인이 리그 평균일 때의 구위.",
      c2: "+(빨강) = 구위를 올린 요인, −(파랑) = 깎은 요인. 여러 투구를 묶은 값은 투구별 기여의 평균.",
      c3: "서로 얽힌 변수(수직 무브먼트·수직 가속도·패스트볼 대비 IVB 차 등)는 기여를 나눠 가지므로 8개 요인 그룹으로 묶음.",
      c4: "모델이 점수를 매긴 이유일 뿐, 그 요인을 바꾸면 결과가 그만큼 바뀐다는 인과 관계는 아님.",
      c5: "진입각 = HAVAA(높이 보정 VAA). 같은 구종·같은 높이 평균 VAA보다 평평하면 +, 가파르면 − (FanGraphs Alex Chamberlain의 VAA Above Average). 좌투수는 수평 성분을 우투 기준으로 반전.",
      c6: "존에서 크게 벗어난 볼과 사구는 점수·근거 없음.",
    },
    // 변수별 해석 가이드 (구위모델_변수명세.xlsx 기준, v4 입력 변수). groups 순서 = 요인 그룹 순서
    guide: {
      summary: "변수별 해석",
      intro: [
        "좌투수의 좌우 성분(수평 무브먼트, 릴리스 좌우, 회전축, 패스트볼 대비 수평 차)은 우투 기준으로 반전. 수평 무브먼트 + = 글러브 쪽, − = 팔 쪽.",
        "리그 평균 = 2025 시즌 같은 구종 평균. 아래는 모델이 학습한 일반 경향이며, 공 하나의 기여 부호는 다른 변수와의 조합에 따라 바뀔 수 있음.",
        "궤적 초기값·가속도(vx0·vz0·ax·az 등)와 원값 VAA·HAA는 제외 : 릴리스 위치와 합치면 홈플레이트 도달 위치를 거의 그대로 재현(R² 0.99998). 구종 코드도 v4부터 제외 → 궤적이 같으면 구종 이름과 무관하게 같은 점수.",
      ],
      groups: [
        {
          vars: [
            {
              name: "구속 (release_speed)",
              def: "릴리스 시점 속도, mph. 리그 평균 FF 94.5 · SI 93.8 · FC 89.7 · SL 86.1 · CH 85.8 · CU 79.6",
              read: [
                "구종 안에서의 상대 위치로 읽음. 모델은 구속을 무브먼트·릴리스와 함께 보므로, 빠르지만 무브먼트가 평범한 공은 구속만큼 점수가 오르지 않음.",
                "브레이킹볼은 구속과 무브먼트가 맞바뀜. 고속 슬라이더·커터형은 구속 +, 무브먼트 −로 갈리는 경우가 흔해 두 요인을 합쳐서 볼 것.",
                "릴리스 구속 기준. 체감 구속 차이는 익스텐션 요인에 반영.",
              ],
            },
            {
              name: "주 패스트볼 대비 구속 차 (velo_diff)",
              def: "이 공 구속 − 같은 시즌 정규시즌 주 패스트볼(FF·SI·FC 중 최다 구종) 평균, mph. 주 패스트볼 자신은 0 근처",
              read: [
                "오프스피드의 타이밍 교란. 차이가 작으면 패스트볼 타이밍에 맞고, 지나치게 크면 구속만으로 구종이 드러남. 무브먼트 분리(IVB·수평 차)와 묶어서 볼 것.",
                "기준은 투수 본인의 패스트볼. 같은 86 mph 체인지업도 97 mph 투수와 92 mph 투수에게서 평가가 다름.",
                "진행 중인 시즌은 패스트볼 평균이 바뀌면 지난 투구 값도 소급 변경.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "수직 무브먼트, IVB (pfx_z)",
              def: "중력을 뺀, 회전에 의한 수직 이동, in. + = 덜 떨어짐. 리그 평균 FF 15.8 · SI 7.4 · CH 4.6 · SL 1.9 · CU −9.9",
              read: [
                "팔 각도와 함께 읽음. 높은 IVB는 오버핸드일수록 쉽게 나오므로, 낮은 팔 각도의 높은 IVB가 더 희소함.",
                "포심은 IVB가 높을수록 헛스윙·뜬공 쪽이지만 진입각과 효과가 겹침. IVB가 높아도 릴리스가 높고 익스텐션이 짧아 진입각이 가파르면 효과 감소.",
                "싱커·체인지업·스플리터·커브는 대체로 낮을수록(더 떨어질수록) 유리. 구종별로 좋은 방향이 반대.",
              ],
            },
            {
              name: "주 패스트볼 대비 IVB 차 (ivb_diff)",
              def: "이 공 IVB − 주 패스트볼 평균 IVB, in",
              read: [
                "수직 분리도. 패스트볼처럼 출발해 아래로 갈라지는 스플리터·커브는 절대 IVB보다 이 차이가 위력을 더 잘 설명.",
                "포심 IVB가 큰 투수일수록 같은 체인지업도 분리도가 커짐 → 레퍼토리 단위 평가.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "수평 무브먼트 (pfx_x)",
              def: "회전에 의한 좌우 이동, in. + = 글러브 쪽, − = 팔 쪽 (우투 기준). 리그 평균 FF −7.8 · SI −15.2 · CH −14.3 · FC +2.1 · SL +4.5 · ST +13.7",
              read: [
                "좋은 방향이 구종마다 다름 : 싱커·체인지업은 팔 쪽(−), 스위퍼·슬라이더는 글러브 쪽(+). 포심은 수평보다 IVB 비중이 크고, 팔 쪽 런이 지나치면 싱커형 궤적에 가까워짐.",
                "팔 각도가 낮을수록 팔 쪽 런이 자연스럽게 커짐. 같은 값이면 오버핸드 투수의 큰 런이 더 이례적.",
              ],
            },
            {
              name: "주 패스트볼 대비 수평 차 (hb_diff)",
              def: "이 공 수평 무브먼트 − 주 패스트볼 평균 수평 무브먼트, in",
              read: [
                "좌우 분리도. 스위퍼·슬라이더는 클수록 유리. 체인지업은 좌우로 패스트볼과 붙고 수직으로 갈라질 때 효과가 큼. IVB 차와 함께 2차원으로 볼 것.",
                "주 패스트볼이 싱커인 투수는 기준점이 팔 쪽으로 크게 옮겨 가 있어 슬라이더의 이 값이 자동으로 커짐.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "HAVAA, 높이 보정 VAA (vaa_aa)",
              def: "VAA − (구종별 a + b·plate_z) 잔차, °. + = 같은 구종·같은 높이 평균보다 평평, − = 가파름. 원값 VAA 리그 평균 FF −4.8 · SI −5.9 · SL −7.5 · CU −9.5. 투구 높이는 보정에만 쓰고 모델 입력에는 없음",
              read: [
                "포심의 핵심 지표. 존 상단 포심은 평평할수록 배트 경로 위로 지나가 헛스윙 증가. 원값 VAA는 높게 던지기만 해도 평평해지므로 높이를 뺀 값으로 투수 고유의 평평함만 봄.",
                "낮은 릴리스·긴 익스텐션·높은 IVB·빠른 구속의 결과라 수직 무브먼트·릴리스 위치 요인과 기여를 나눠 가짐. 이 요인만 크게 +면 다른 요인의 몫이 여기로 몰렸을 수 있음.",
                "브레이킹볼·오프스피드는 다른 방향으로 학습될 수 있음. 구종별 페이지에서 부호 확인.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "릴리스 높이 (release_pos_z)",
              def: "공을 놓는 순간 지면에서의 높이, ft. 리그 평균 FF 5.8",
              read: [
                "같은 IVB면 릴리스가 낮을수록 진입각이 평평. 이 효과 일부는 HAVAA 요인으로 넘어감.",
                "키·투구 자세에 따라 달라지므로 팔 각도와 함께 읽음. 키에 비해 낮은 릴리스가 의미 있는 신호.",
              ],
            },
            {
              name: "릴리스 좌우 (release_pos_x)",
              def: "공을 놓는 순간의 좌우 위치, ft. + = 1루 쪽 (우투 기준). 우투는 대개 음수(3루 쪽), 절댓값이 클수록 몸 바깥에서 놓는 공",
              read: [
                "릴리스가 넓을수록 타자에게 각도가 생김(특히 같은 손 타자 상대 스위퍼). 타자 손이 입력에 없어 좌·우타자 평균으로만 반영.",
              ],
            },
            {
              name: "팔 각도 (arm_angle)",
              def: "Savant 팔 각도, °. 0 = 수평 사이드암, 90 = 완전 오버핸드. 리그 평균 FF 39.8 · SI 32.5",
              read: [
                "단독 효과보다 '이 팔 각도에서 이 무브먼트가 나오는가'의 기준점. 기대 무브먼트를 벗어나는 공(낮은 각도의 높은 IVB, 높은 각도의 큰 팔 쪽 런)이 고득점 패턴.",
                "극단적인 팔 각도는 표본이 적어 기여가 불안정할 수 있음.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "익스텐션 (release_extension)",
              def: "투수판에서 릴리스 지점까지의 거리, ft. 리그 평균 FF 6.5",
              read: [
                "길수록 홈에 가까운 곳에서 출발 → 반응 시간 감소(체감 구속↑), 진입각 평평. 구속 요인은 릴리스 구속만 보므로 체감 구속 차이는 이 요인 몫.",
                "리그 전체로는 기여가 작은 편. 크게 나오면 대부분 리그 분포의 끝쪽 익스텐션.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "회전수 (release_spin_rate)",
              def: "분당 회전수, rpm. 리그 평균 FF 2,323 · SL 2,432 · ST 2,595 · CU 2,594 · CH 1,790 · FS 1,344",
              read: [
                "회전 효율은 입력에 없고, 회전수 효과의 대부분은 이미 무브먼트에 반영. 이 요인은 '같은 무브먼트를 만드는 데 회전이 얼마나 들었나'에 가까운 남은 정보.",
                "구속과 함께 오르므로 회전수/구속(Bauer Units) 관점이 더 유용.",
                "스플리터·체인지업은 낮은 회전수가 낙차로 이어지므로 높을수록 좋다고 읽으면 안 됨.",
              ],
            },
            {
              name: "회전축 (spin_axis)",
              def: "Savant 회전축, °. 좌투는 360 − 값으로 우투 기준. 180 = 순수 백스핀, 0·360 = 순수 탑스핀, 90 부근 = 글러브 쪽 사이드스핀. 리그 평균 FF 215 · SI 226 · CH 241 · SL 117 · ST 64 · CU 43",
              read: [
                "관측(Hawk-Eye) 회전축. 무브먼트 추정 회전축과의 차이(seam-shifted wake)는 별도 입력이 없지만, 회전축과 실제 무브먼트가 함께 들어가 모델이 간접적으로 학습할 수 있음.",
                "포심은 180에 가까울수록(순수 백스핀) IVB 증가, 240 쪽으로 갈수록 팔 쪽 런 증가. 무브먼트 요인과 정보가 겹쳐 함께 읽을 것.",
              ],
            },
          ],
        },
        {
          vars: [
            {
              name: "투구손 (p_throws)",
              def: "좌투 L / 우투 R. 좌우 성분은 우투 기준으로 반전한 뒤 입력",
              read: [
                "반전 후에도 남는 좌·우투 평균 차이만 담음. 타자 손이 입력에 없어 플래툰 효과는 미반영.",
                "v4부터 구종 코드 제외. 이름이 아니라 궤적으로 평가하므로, 경계에 있는 공(커터↔슬라이더, 슬라이더↔스위퍼)은 물리량으로 읽을 것.",
              ],
            },
          ],
        },
      ],
    },
  },
};

export type Dict = typeof ko;
