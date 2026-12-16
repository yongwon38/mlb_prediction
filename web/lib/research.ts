// /research 수치 (v2, SABR 제출본). 출처 = experiments/sabr_validation_v2.py -> outputs/sabr_v2/ (2026-12-17 실행)
// 정규시즌, eligible 투구 (점수가 매겨진 투구 : waste · 몸에 맞는 공 · 추적값 결측 제외), seed 42, 모델 재학습 없음
// 문구는 i18n research. 수치를 바꾸면 outputs/sabr_v2 CSV 와 같은지 확인한다 (대조표 docs/sabr/sources_v2.md)
// v1 원고 = git 태그 sabr-manuscript-v1, docs/sabr/manuscript_v1/
import PATHS from "./research_paths.json";
import type { PathPoint } from "@/components/research/ResearchCharts";

export interface LeaderRow {
  name: string;
  id: number;
  pt: string;
  n: number;
  stuff: number;
  w: number; // 헛스윙 경로 (점수 단위, 기준 점수 대비)
  c: number; // 타구 경로
  whiff: number;
  xwobacon: number;
  bip: number; // xwOBAcon 이 있는 인플레이 타구 수
}

/** [값, 95% 하한, 95% 상한] (투수 군집 bootstrap 1000) */
export type CI = [number, number, number];
// 자체 모델 비교는 LightGBM 만 (사용자 결정, HOF-Net 제외)
type Duo = { chin: number; lgbm: number };

/** Meyer · Bassitt 같은 사례 프로필 (case_pairs_2026.csv) */
export interface CaseRow {
  name: string;
  id: number;
  pt: string;
  n: number;
  stuff: number;
  w: number;
  c: number;
  pi: number;
  mu: number;
  whiff: number;
  csw: number;
  xc: number;
  barrel: number;
  gb: number;
  ev: number;
  la: number;
  bip: number;
}

const meyer: CaseRow = { name: "Max Meyer", id: 676974, pt: "ST", n: 431, stuff: 69.51, w: 22.93, c: -2.847, pi: 0.67, mu: 0.175, whiff: 0.341, csw: 0.367, xc: 0.38, barrel: 0.085, gb: 0.447, ev: 88.9, la: 12.1, bip: 94 };
const bassitt: CaseRow = { name: "Chris Bassitt", id: 605135, pt: "CU", n: 316, stuff: 68.88, w: 11.2, c: 8.26, pi: 0.543, mu: 0.128, whiff: 0.29, csw: 0.32, xc: 0.311, barrel: 0.045, gb: 0.258, ev: 83.8, la: 22.8, bip: 66 };

export const RESEARCH = {
  published: "2026-12-16",
  revised: "2026-12-17",
  launched: "2026-10-03",
  model: { name: "CHIN v3.1-Lite", ckpt: "11873ec4e7954c8a", seed: 42 },
  // eligible 정규시즌 투구 수 (summary.json n_pitches_eligible)
  pitches: { y2024: 626000, y2025: 630717, y2026: 613643 },
  baseGrade: 49.42, // S0 : 기준 투구 64개의 평균 점수 (summary.json S0)
  groups2026: { g100: 1792, g300: 655 },
  // 분해 점검 (log.txt) : |점수 − S0 − (D_W + D_C)| 최대, |pred − (1−π̂)μ̂| 최대
  check: { pathSum: 1.41e-3, product: 3.0e-4 },

  // ---------------------------------------------------------------- 검증 (metrics_validity.csv · metrics_validity_delta_2026.csv)
  validity: {
    groups: { y2026: 1792, y2024: 1745, valid25: 256 },
    y2026: { chin: { whiff: 0.789, xwobacon: -0.154 }, lgbm: { whiff: 0.768, xwobacon: -0.189 } },
    y2024: { chin: 0.784, lgbm: 0.753 } as Duo,
    valid25: { chin: 0.732, lgbm: 0.699 } as Duo,
  },
  delta: { lgbm: [0.021, 0.009, 0.033] } as Record<"lgbm", CI>,
  // V2 · V3 (metrics_stability_predictive.csv) : forward = 2025→2026, retro = 2024→2025 (2025 = 학습 시즌 결과)
  stability: {
    forward: { groups: 1113, chin: 0.941, lgbm: 0.933, whiff: 0.809 },
    retro: { groups: 1094, chin: 0.953, lgbm: 0.94, whiff: 0.813 },
  },
  predictive: {
    forward: { chin: 0.807, lgbm: 0.789, whiff: 0.811 },
    retro: { chin: 0.826, lgbm: 0.768, whiff: 0.822 },
  },
  // V4 (metrics_split_half_2026.csv, within_pitch_type = True)
  splitHalf: { groups: 1687, stuffR: 0.976, stuffK: 3.92, whiffR: 0.527, whiffK: 78.2, halfPitches: 156, halfSwings: 87 },
  // R 실측 안정화 (stability_curve_2026.csv) : 서로 겹치지 않는 두 표본, 구종 평균 제거, 200회 반복
  curve: {
    ns: [5, 10, 20, 50, 100],
    stuff: { groups: 1072, r: [0.818, 0.9, 0.947, 0.978, 0.989], lo: [0.799, 0.889, 0.942, 0.9755, 0.988], hi: [0.8352, 0.912, 0.953, 0.981, 0.99], model: [0.56, 0.718, 0.836, 0.927, 0.962] },
    whiff: { groups: 494, r: [0.0753, 0.142, 0.255, 0.453, 0.624], lo: [-0.025, 0.056, 0.18, 0.394, 0.581], hi: [0.168, 0.237, 0.331, 0.512, 0.662], model: [0.06, 0.113, 0.204, 0.39, 0.561] },
  },
  // H 헤드 원출력 (summary.json heads · head_calibration_2026.csv)
  heads: {
    piTarget: 0.396, wOverWB: 0.385, piSwings: 0.39, wOverSwing: 0.228, muBip: 0.16, hitBip: 0.155,
    rhoPiWWB: 0.843, rhoPiWhiff: 0.863,
    deciles: { lo: [0.176, 0.162], hi: [0.621, 0.604], maxGap: 0.024 },
  },

  // ---------------------------------------------------------------- 외부 기준 (experiments/sabr_benchmark_fg.py -> benchmark_fg_*.csv, summary.json)
  // FanGraphs 2026 Stuff+ · PitchingBot Stuff (저자가 12/17 내려받음, 이름으로 연결, SL·ST 는 SL 로 합침). 2026 100구+ 투수×구종
  benchmark: {
    groups: 1758, pitchers: 593, matchShare: 0.999, ipR: 0.994,
    // 구종 안 ρ [whiff%, xwOBAcon, RV/100] (각 CI)
    within: {
      stuffPlus: [[0.398, 0.357, 0.436], [-0.173, -0.221, -0.123], [0.248, 0.2, 0.298]],
      bot: [[0.327, 0.279, 0.374], [-0.122, -0.17, -0.07], [0.215, 0.164, 0.266]],
      lgbm: [[0.43, 0.388, 0.472], [-0.12, -0.167, -0.071], [0.223, 0.172, 0.275]],
      chin: [[0.447, 0.405, 0.487], [-0.112, -0.162, -0.063], [0.21, 0.163, 0.26]],
      w: [[0.453, 0.411, 0.492], [-0.103, -0.15, -0.055], [0.205, 0.156, 0.257]],
      c: [[0.178, 0.133, 0.22], [-0.112, -0.164, -0.061], [0.102, 0.053, 0.149]],
      pi: [[0.45, 0.409, 0.491], [-0.098, -0.144, -0.051], [0.2, 0.153, 0.253]],
      mu: [[-0.165, -0.208, -0.119], [0.109, 0.058, 0.159], [-0.099, -0.145, -0.05]], // 타자 기준 (+ = 피해 큼)
    } as Record<"stuffPlus" | "bot" | "lgbm" | "chin" | "w" | "c" | "pi" | "mu", [CI, CI, CI]>,
    // 전체 (구종 섞음) whiff% ρ : Stuff+ 는 구종 간 척도가 run value 기준이라 전체 비교는 공정하지 않음
    pooledWhiff: { stuffPlus: 0.357, bot: 0.202, lgbm: 0.773, chin: 0.796 },
    // CHIN − 외부, 구종 안 [whiff%, xwOBAcon, RV/100] (xwOBAcon 은 + = CHIN 이 약함)
    deltaWithin: {
      stuffPlus: [[0.049, 0.012, 0.086], [0.06, 0.018, 0.104], [-0.038, -0.083, 0.007]],
      bot: [[0.12, 0.076, 0.162], [0.009, -0.031, 0.053], [-0.005, -0.048, 0.038]],
    } as Record<"stuffPlus" | "bot", [CI, CI, CI]>,
    agree: { chinStuffPlus: 0.567, chinBot: 0.569, stuffPlusBot: 0.588 }, // 구종 안 ρ
    // 외부 점수를 고정한 구종 안 부분 상관 (benchmark_fg_partial_2026.csv)
    partial: {
      stuffPlus: { wWhiff: [0.309, 0.26, 0.352], cXc: [-0.052, -0.105, 0.001] },
      bot: { wWhiff: [0.34, 0.293, 0.385], cXc: [-0.089, -0.142, -0.034] },
    } as Record<"stuffPlus" | "bot", Record<"wWhiff" | "cXc", CI>>,
    // 같은 구종 · 외부 점수 5분위 칸 안 경로 상위 절반 − 하위 절반 (benchmark_fg_bins_2026.csv)
    bins: {
      stuffPlus: { whiff: [0.0301, 0.0238, 0.0359], xc: [-0.0049, -0.0115, 0.0017] },
      bot: { whiff: [0.0344, 0.0281, 0.0405], xc: [-0.0081, -0.0152, -0.0021] },
    } as Record<"stuffPlus" | "bot", Record<"whiff" | "xc", CI>>,

    // v2.1 구종 간 위치 : 매칭 그룹 전체 중 백분위(높을수록 좋음, xwOBAcon 은 뒤집음)의 구종 평균 [값, 95% 구간] (benchmark_fg_by_type_2026.csv, 표시 반올림이 겹치지 않게 넷째 자리)
    byType: [
      { pt: "SI", groups: 308, chin: [0.1199, 0.1102, 0.1298], lgbm: [0.1845, 0.172, 0.1978], sp: [0.4995, 0.4749, 0.5221], bot: [0.4991, 0.4761, 0.5232], whiff: [0.1512, 0.1387, 0.163], xc: [0.5225, 0.4966, 0.5504], rv: [0.4761, 0.4473, 0.5046] },
      { pt: "FC", groups: 168, chin: [0.3647, 0.3454, 0.3853], lgbm: [0.4194, 0.3973, 0.4412], sp: [0.3399, 0.3079, 0.3717], bot: [0.4873, 0.4503, 0.5243], whiff: [0.4437, 0.4146, 0.4745], xc: [0.4631, 0.4245, 0.5007], rv: [0.4619, 0.4245, 0.5012] },
      { pt: "FA", groups: 472, chin: [0.3801, 0.3658, 0.3933], lgbm: [0.3366, 0.3228, 0.3489], sp: [0.4494, 0.4298, 0.4673], bot: [0.5116, 0.4923, 0.5298], whiff: [0.3697, 0.3545, 0.3838], xc: [0.4001, 0.3812, 0.4219], rv: [0.4536, 0.4333, 0.4746] },
      { pt: "CH", groups: 214, chin: [0.713, 0.6928, 0.7328], lgbm: [0.7514, 0.7315, 0.7706], sp: [0.3712, 0.3351, 0.4093], bot: [0.4964, 0.4606, 0.5299], whiff: [0.6995, 0.6749, 0.7238], xc: [0.6162, 0.5835, 0.6495], rv: [0.5566, 0.524, 0.5911] },
      { pt: "CU", groups: 128, chin: [0.7496, 0.7167, 0.7773], lgbm: [0.6469, 0.6104, 0.6832], sp: [0.5769, 0.5339, 0.6204], bot: [0.4901, 0.4429, 0.5336], whiff: [0.6855, 0.6548, 0.7166], xc: [0.5229, 0.4691, 0.5731], rv: [0.5264, 0.4768, 0.5751] },
      { pt: "SL", groups: 395, chin: [0.7475, 0.7342, 0.7611], lgbm: [0.7425, 0.7297, 0.7549], sp: [0.6645, 0.6446, 0.6836], bot: [0.5031, 0.4804, 0.5229], whiff: [0.7343, 0.7193, 0.7487], xc: [0.5406, 0.5161, 0.5668], rv: [0.5359, 0.5105, 0.5622] },
      { pt: "FS", groups: 48, chin: [0.7629, 0.7185, 0.8062], lgbm: [0.7979, 0.7538, 0.8411], sp: [0.5555, 0.472, 0.6389], bot: [0.481, 0.4079, 0.5536], whiff: [0.779, 0.7237, 0.8263], xc: [0.6287, 0.5596, 0.6956], rv: [0.6671, 0.6035, 0.7283] },
      { pt: "KC", groups: 25, chin: [0.8608, 0.8085, 0.9057], lgbm: [0.7259, 0.6514, 0.7987], sp: [0.5595, 0.4442, 0.6774], bot: [0.4672, 0.3554, 0.5881], whiff: [0.7609, 0.6865, 0.8258], xc: [0.3775, 0.2707, 0.495], rv: [0.4376, 0.3145, 0.5648] },
    ] as { pt: string; groups: number; chin: CI; lgbm: CI; sp: CI; bot: CI; whiff: CI; xc: CI; rv: CI }[],
    // v2.1 Stuff+ 가 같은 쌍 (같은 구종, 300구+, |ΔStuff+| ≤ 1, |ΔCHIN| ≤ 3) (summary.json pairs, benchmark_fg_pairs_2026.csv)
    pairs: {
      n: 2027, pitches: 579, whiff: 0.548, xc: 0.503,
      big: { n: 14, whiff: 8, xc: 10 },
      rows: [
        { pt: "SL", dR: 13.7, w: { name: "Dustin May", sp: 111, bot: 72, stuff: 64.1, w: 17.0, c: -2.4, whiff: 0.2718, xc: 0.425, bip: 64 },
          c: { name: "Cade Gibson", sp: 112, bot: 60, stuff: 62.1, w: 9.2, c: 3.5, whiff: 0.2235, xc: 0.372, bip: 67 } },
        { pt: "CU", dR: 12.6, w: { name: "Spencer Arrighetti", sp: 107, bot: 64, stuff: 57.9, w: 11.5, c: -3.1, whiff: 0.3669, xc: 0.292, bip: 79 },
          c: { name: "Noah Cameron", sp: 107, bot: 46, stuff: 60.6, w: 6.5, c: 4.6, whiff: 0.2717, xc: 0.341, bip: 76 } },
        { pt: "FA", dR: 10.6, w: { name: "Emerson Hancock", sp: 92, bot: 42, stuff: 49.5, w: 0.8, c: -0.7, whiff: 0.1936, xc: 0.4, bip: 164 },
          c: { name: "Tanner Bibee", sp: 91, bot: 39, stuff: 47.4, w: -5.5, c: 3.5, whiff: 0.1297, xc: 0.359, bip: 142 } },
      ],
    },
    // v2.1 글에 나오는 공의 외부 점수, 구종 안 백분위 (summary.json cases ; Meyer 는 FanGraphs SL = 슬라이더+스위퍼 합본)
    cases: {
      meyer: { sp: 101, bot: 64, chin: 70.0, merged: true, spPct: 0.3063, botPct: 0.8987, chinPct: 0.9823 },
      bassitt: { sp: 113, bot: 50, chin: 68.9, merged: false, spPct: 0.7891, botPct: 0.5234, chinPct: 0.9141 },
      liberatore: { sp: 118, bot: 61, chin: 69.7, merged: false, spPct: 0.875, botPct: 0.7969, chinPct: 0.9297 },
      bibee: { sp: 102, bot: 43, chin: 47.5, merged: false, spPct: 0.6071, botPct: 0.2045, chinPct: 0.9708 },
    },
  },

  // ---------------------------------------------------------------- 경로 타당성 (path_validity_within_type_2026.csv, 300구+ 655개)
  pathValidity: {
    groups: 655,
    rows: [
      { key: "wWhiff", pooled: [0.862, 0.84, 0.882], within: [0.553, 0.484, 0.609] },
      { key: "piWhiff", pooled: [0.863, 0.84, 0.883], within: [0.546, 0.472, 0.602] },
      { key: "cXc", pooled: [-0.342, -0.413, -0.269], within: [-0.207, -0.285, -0.119] },
      { key: "muXc", pooled: [0.339, 0.266, 0.41], within: [0.201, 0.113, 0.279] },
      { key: "cBarrel", pooled: [-0.295, -0.364, -0.218], within: [-0.147, -0.224, -0.066] },
      { key: "cGb", pooled: [0.253, 0.181, 0.328], within: [0.019, -0.056, 0.101] },
      { key: "cWhiff", pooled: [0.442, 0.372, 0.505], within: [0.327, 0.251, 0.391] },
    ] as { key: "wWhiff" | "piWhiff" | "cXc" | "muXc" | "cBarrel" | "cGb" | "cWhiff"; pooled: CI; within: CI }[],
    // 구종별 ρ(타구 경로, xwOBAcon) (path_validity_by_type_2026.csv)
    byType: [
      { pt: "ST", groups: 47, rho: -0.42 },
      { pt: "SI", groups: 135, rho: -0.361 },
      { pt: "CH", groups: 58, rho: -0.291 },
      { pt: "SL", groups: 72, rho: -0.287 },
      { pt: "FS", groups: 21, rho: -0.125 },
      { pt: "FF", groups: 237, rho: -0.101 },
      { pt: "FC", groups: 47, rho: -0.017 },
      { pt: "CU", groups: 29, rho: 0.009 },
    ],
  },
  // 경로 크기 (summary.json path_size)
  pathSize: { pitchSdW: 8.7, pitchSdC: 2.57, pitchCorr: 0.361, groupSdW: 7.54, groupSdC: 1.94, groupCorr: 0.368, groupSdStuff: 8.45 },
  // 해마다 r (summary.json year_over_year_2025_2026) · 다음 시즌 ρ (path_next_season_2025_2026.csv), 1,113개
  nextSeason: {
    groups: 1113,
    yoy: { w: 0.949, c: 0.872, stuff: 0.941, whiff: 0.809, xc: 0.131 },
    whiff: {
      pooled: { w: [0.804, 0.781, 0.822], stuff: [0.807, 0.786, 0.825], self: [0.811, 0.786, 0.832], delta: [-0.007, -0.031, 0.017] },
      within: { w: [0.479, 0.422, 0.522], stuff: [0.464, 0.41, 0.504], self: [0.541, 0.486, 0.589], delta: [-0.062, -0.115, -0.017] },
    } as Record<"pooled" | "within", Record<"w" | "stuff" | "self" | "delta", CI>>,
    contact: {
      pooled: { c: [-0.227, -0.28, -0.165], stuff: [-0.168, -0.227, -0.112], self: [0.155, 0.096, 0.215], delta: [0.072, 0.001, 0.138] },
      within: { c: [-0.098, -0.151, -0.034], stuff: [-0.131, -0.189, -0.066], self: [0.057, -0.004, 0.127], delta: [0.041, -0.04, 0.115] },
    } as Record<"pooled" | "within", Record<"c" | "stuff" | "self" | "delta", CI>>,
  },

  // ---------------------------------------------------------------- 같은 점수, 다른 구성 (same_grade_*.csv)
  sameGrade: {
    // 2025 100구+ 로 적합 -> 2026 100구+ 에서 시험. coef = R (= D_W − D_C) 10점당 결과 변화
    whiff: { nTrain: 1800, nTest: 1791, r2m0: 0.6645, r2m1: 0.6658, dR2: [0.0014, -0.0041, 0.0071] as CI, coef25: 0.0286, coef26: [0.0206, 0.0099, 0.0327] as CI },
    xc: { nTrain: 1800, nTest: 1791, r2m0: 0.0988, r2m1: 0.0623, dR2: [-0.0365, -0.0577, -0.0169] as CI, coef25: 0.0433, coef26: [0.006, -0.0039, 0.0153] as CI },
    // 구종 + 점수 + 점수² 로 보정한 R 삼분위별 편차 (same_grade_terciles_2026.csv)
    terciles: {
      groups: [597, 593, 601],
      whiff: [[-0.0087, -0.0135, -0.0045], [0.0031, -0.0023, 0.0082], [0.006, 0.0013, 0.0112]] as CI[],
      xc: [[-0.0028, -0.0068, 0.0017], [0.0042, -0.0001, 0.0084], [-0.0013, -0.0061, 0.0032]] as CI[],
      gb: [[0.0034, -0.0054, 0.0115], [-0.0037, -0.0116, 0.0045], [0.0002, -0.0087, 0.0085]] as CI[],
      stuff: [0.03, 0.12, 0.74],
    },
    pairs: { n: 388, whiff: [0.582, 0.477, 0.704] as CI, xc: [0.485, 0.367, 0.61] as CI, gb: [0.438, 0.309, 0.571] as CI },
  },

  // ---------------------------------------------------------------- 사례 (case_pairs_2026.csv)
  cases: {
    meyer,
    bassitt,
    // 같은 구종 (스위퍼) 근접 점수 쌍 : [헛스윙 쪽, 타구 쪽]
    sweeperPairs: [
      [
        { name: "Dustin May", id: 669160, pt: "ST", stuff: 64.07, w: 17.0, c: -2.35, whiff: 0.272, xc: 0.425, bip: 64 },
        { name: "Trevor Rogers", id: 669432, pt: "ST", stuff: 63.93, w: 7.41, c: 7.1, whiff: 0.312, xc: 0.295, bip: 62 },
      ],
      [
        { name: "Max Meyer", id: 676974, pt: "ST", stuff: 69.51, w: 22.93, c: -2.847, whiff: 0.341, xc: 0.38, bip: 94 },
        { name: "Sam Moll", id: 594580, pt: "ST", stuff: 69.25, w: 14.76, c: 5.06, whiff: 0.349, xc: 0.295, bip: 41 },
      ],
      [
        { name: "Logan Webb", id: 657277, pt: "ST", stuff: 51.66, w: 6.78, c: -4.54, whiff: 0.202, xc: 0.386, bip: 63 },
        { name: "Jakob Junis", id: 596001, pt: "ST", stuff: 51.5, w: 0.28, c: 1.8, whiff: 0.179, xc: 0.328, bip: 69 },
      ],
      [
        { name: "Jack Perkins", id: 678022, pt: "ST", stuff: 60.91, w: 11.63, c: -0.14, whiff: 0.361, xc: 0.435, bip: 81 },
        { name: "Taylor Rogers", id: 573124, pt: "ST", stuff: 61.04, w: 6.28, c: 5.33, whiff: 0.202, xc: 0.296, bip: 98 },
      ],
    ] as { name: string; id: number; pt: string; stuff: number; w: number; c: number; whiff: number; xc: number; bip: number }[][],
    // 요인 묶음별 기여 (EXPLAIN_GROUPS 순서, 조합 효과 몫 포함) : [헛스윙 경로, 타구 경로]
    factors: {
      meyer: [[4.9, -0.58], [9.01, 0.43], [2.72, -0.63], [-0.13, -0.06], [-0.27, -0.21], [-2.28, 0.2], [9.75, -1.84], [-0.77, -0.15]],
      bassitt: [[6.94, 4.74], [3.67, 0.61], [-2.41, 1.15], [1.39, -0.14], [0.31, 1.03], [0.14, 0.75], [1.12, 0.58], [0.04, -0.46]],
    } as Record<"meyer" | "bassitt", [number, number][]>,
    // 물리량 평균 (ph_*) : 구속 mph, IVB · HB in (좌투 반전), 보정 진입각 °, 회전 rpm, 팔 각도 °, 익스텐션 ft, 주 직구 대비 구속 · IVB · HB 차
    physics: {
      meyer: { velo: 88.9, ivb: -6.1, hb: 8.8, vaa: -7.4, spin: 2790, arm: 40.0, ext: 6.0, dv: -6.2, divb: -23.5, dhb: 18.0 },
      bassitt: { velo: 71.3, ivb: -12.8, hb: 16.4, vaa: -10.0, spin: 2330, arm: 37.4, ext: 6.3, dv: -21.0, divb: -18.6, dhb: 33.1 },
    },
    // 가장 큰 단일 조합 항 (top_sets)
    topSets: {
      meyer: [{ set: [0, 1], pts: 4.75 }, { set: [1, 2], pts: -3.41 }, { set: [6], pts: 2.37 }],
      bassitt: [{ set: [0, 1], pts: -11.09 }, { set: [0, 2], pts: -7.11 }, { set: [1, 2], pts: -3.26 }],
    },
  },

  // ---------------------------------------------------------------- 리더보드 (leaders_*_2026.csv, 300구+ 상위 10)
  leadersWhiff: [
    { name: "Nolan McLean", id: 690997, pt: "CU", n: 329, stuff: 71.0, w: 26.3, c: -4.7, whiff: 0.348, xwobacon: 0.299, bip: 49 },
    { name: "Max Meyer", id: 676974, pt: "SL", n: 410, stuff: 70.5, w: 24.8, c: -3.7, whiff: 0.366, xwobacon: 0.347, bip: 60 },
    { name: "Max Meyer", id: 676974, pt: "ST", n: 431, stuff: 69.5, w: 22.9, c: -2.8, whiff: 0.341, xwobacon: 0.38, bip: 94 },
    { name: "Logan Gilbert", id: 669302, pt: "FS", n: 301, stuff: 73.9, w: 21.4, c: 3.1, whiff: 0.411, xwobacon: 0.31, bip: 61 },
    { name: "Erik Miller", id: 669062, pt: "SL", n: 303, stuff: 71.7, w: 21.3, c: 0.9, whiff: 0.522, xwobacon: 0.362, bip: 30 },
    { name: "Andrew Alvarez", id: 674841, pt: "SL", n: 303, stuff: 70.1, w: 20.8, c: -0.1, whiff: 0.354, xwobacon: 0.414, bip: 57 },
    { name: "Mason Miller", id: 695243, pt: "SL", n: 492, stuff: 72.9, w: 19.9, c: 3.5, whiff: 0.551, xwobacon: 0.228, bip: 46 },
    { name: "Jeff Hoffman", id: 656546, pt: "SL", n: 439, stuff: 68.4, w: 18.8, c: 0.1, whiff: 0.475, xwobacon: 0.372, bip: 52 },
    { name: "Dustin May", id: 669160, pt: "ST", n: 343, stuff: 64.1, w: 17.0, c: -2.4, whiff: 0.272, xwobacon: 0.425, bip: 64 },
    { name: "José Soriano", id: 667755, pt: "KC", n: 625, stuff: 67.5, w: 16.7, c: 1.4, whiff: 0.404, xwobacon: 0.417, bip: 89 },
  ] as LeaderRow[],
  leadersContact: [
    { name: "Chris Bassitt", id: 605135, pt: "CU", n: 316, stuff: 68.9, w: 11.2, c: 8.3, whiff: 0.29, xwobacon: 0.311, bip: 66 },
    { name: "Trey Yesavage", id: 702056, pt: "FS", n: 321, stuff: 73.8, w: 16.4, c: 8.0, whiff: 0.388, xwobacon: 0.309, bip: 65 },
    { name: "Trevor Rogers", id: 669432, pt: "ST", n: 330, stuff: 63.9, w: 7.4, c: 7.1, whiff: 0.312, xwobacon: 0.295, bip: 62 },
    { name: "Matthew Liberatore", id: 669461, pt: "CU", n: 346, stuff: 69.7, w: 13.4, c: 6.8, whiff: 0.372, xwobacon: 0.45, bip: 35 },
    { name: "Tanner Bibee", id: 676440, pt: "SI", n: 574, stuff: 47.5, w: -8.5, c: 6.6, whiff: 0.141, xwobacon: 0.379, bip: 131 },
    { name: "Michael Wacha", id: 608379, pt: "CH", n: 665, stuff: 63.6, w: 7.7, c: 6.5, whiff: 0.252, xwobacon: 0.271, bip: 162 },
    { name: "Landen Roupp", id: 694738, pt: "CU", n: 612, stuff: 64.7, w: 9.2, c: 6.0, whiff: 0.326, xwobacon: 0.319, bip: 98 },
    { name: "Freddy Peralta", id: 642547, pt: "CH", n: 547, stuff: 60.5, w: 5.2, c: 5.9, whiff: 0.26, xwobacon: 0.306, bip: 124 },
    { name: "Taylor Rogers", id: 573124, pt: "ST", n: 476, stuff: 61.0, w: 6.3, c: 5.3, whiff: 0.202, xwobacon: 0.296, bip: 98 },
    { name: "Sean Newcomb", id: 656794, pt: "SV", n: 386, stuff: 68.4, w: 13.8, c: 5.1, whiff: 0.305, xwobacon: 0.34, bip: 56 },
  ] as LeaderRow[],
  // 상호작용 : EXPLAIN_GROUPS 번호 집합, 2026 평균 |효과| 상위 8 (interactions.csv)
  interactions: [
    { set: [0, 1], abs: 2.048 },
    { set: [1, 4], abs: 1.49 },
    { set: [0, 2], abs: 1.122 },
    { set: [1, 2], abs: 1.1 },
    { set: [2, 4], abs: 0.775 },
    { set: [0], abs: 0.618 },
    { set: [1, 3], abs: 0.547 },
    { set: [0, 1, 4], abs: 0.536 },
  ] as { set: number[]; abs: number }[],

  // ---------------------------------------------------------------- 싱커 (by_pitch_type.csv · swing_rv_decomposition_2026.csv · summary.json)
  // stuff = CHIN 평균, lgbm, whiff = 스윙당 헛스윙, foul = 스윙당 파울, xc = xwOBAcon, gb = 땅볼 비율,
  // rvSw = 스윙 100번당 run value (투수 관점, 파울 포함), bias = 자기 타깃 대비 점수 편향 (+ = 모델이 낮게 봄)
  pitchTypes: [
    { pt: "KC", n: 8676, stuff: 62.4, lgbm: 58.2, w: 11.8, c: 1.2, whiff: 0.325, foul: 0.336, xc: 0.38, gb: 0.504, rvSw: 2.08, bias: -6.93 },
    { pt: "CU", n: 36774, stuff: 58.4, lgbm: 55.2, w: 6.8, c: 2.2, whiff: 0.29, foul: 0.362, xc: 0.357, gb: 0.466, rvSw: 2.28, bias: -3.62 },
    { pt: "FS", n: 17946, stuff: 58.2, lgbm: 58.9, w: 6.1, c: 2.7, whiff: 0.326, foul: 0.33, xc: 0.336, gb: 0.517, rvSw: 3.69, bias: 3.12 },
    { pt: "ST", n: 49416, stuff: 58.2, lgbm: 57.8, w: 7.7, c: 1.1, whiff: 0.294, foul: 0.365, xc: 0.342, gb: 0.345, rvSw: 2.54, bias: -1.09 },
    { pt: "SL", n: 78014, stuff: 57.5, lgbm: 56.9, w: 7.9, c: 0.2, whiff: 0.316, foul: 0.344, xc: 0.362, gb: 0.416, rvSw: 2.73, bias: -0.39 },
    { pt: "CH", n: 64132, stuff: 56.5, lgbm: 57.2, w: 4.5, c: 2.6, whiff: 0.296, foul: 0.328, xc: 0.334, gb: 0.5, rvSw: 3.34, bias: 2.31 },
    { pt: "FF", n: 194218, stuff: 48.2, lgbm: 47.2, w: -0.7, c: -0.5, whiff: 0.186, foul: 0.48, xc: 0.384, gb: 0.324, rvSw: 2.22, bias: -0.54 },
    { pt: "FC", n: 50837, stuff: 47.8, lgbm: 48.8, w: -1.1, c: -0.5, whiff: 0.204, foul: 0.422, xc: 0.367, gb: 0.385, rvSw: 2.46, bias: 1.9 },
    { pt: "SI", n: 109676, stuff: 39.7, lgbm: 43.2, w: -9.7, c: 0.0, whiff: 0.116, foul: 0.422, xc: 0.355, gb: 0.541, rvSw: 2.5, bias: 4.01 },
  ],
  // 스윙 결과별 run value, 스윙 100번당 (헛스윙 · 파울 · 인플레이) 와 결과 비율
  swingRV: {
    SI: { whiff: 1.19, foul: 1.89, bip: -0.59, share: { whiff: 0.116, foul: 0.422, bip: 0.461 } },
    FF: { whiff: 2.2, foul: 1.93, bip: -1.91, share: { whiff: 0.186, foul: 0.48, bip: 0.334 } },
    CU: { whiff: 3.58, foul: 1.19, bip: -2.49, share: { whiff: 0.29, foul: 0.362, bip: 0.347 } },
  },
  // 자기 타깃 (헛스윙 0, 인플레이 = 타구 가치 score) 평균 : 예측 vs 실제 (by_pitch_type.csv pred_t · y_real)
  targetCheck: { SI: { pred: 0.1262, real: 0.1172 }, CU: { pred: 0.0782, real: 0.0865 }, FF: { pred: 0.1048, real: 0.106 } },
  // 싱커 안 (300구+ 135개) (summary.json sinker_within)
  sinkerWithin: { groups: 135, cXc: [-0.361, -0.509, -0.192] as CI, muXc: [0.352, 0.185, 0.501] as CI, cGb: [0.158, -0.002, 0.336] as CI, stuffXc: -0.417 },
  // 타구 억제가 가장 좋은 싱커 (BIP 100+, xwOBAcon 오름차순) (sinkers_best_contact_2026.csv)
  sinkersBest: [
    { name: "Jesús Luzardo", id: 666200, n: 481, stuff: 43.8, stuffPct: 0.79, c: 1.36, muPct: 0.83, whiff: 0.1, xc: 0.283, gb: 0.719, bip: 117 },
    { name: "Tyler Rogers", id: 643511, n: 735, stuff: 45.5, stuffPct: 0.93, c: 3.31, muPct: 0.97, whiff: 0.1, xc: 0.288, gb: 0.704, bip: 175 },
    { name: "Adrian Morejon", id: 670970, n: 591, stuff: 49.1, stuffPct: 0.98, c: 3.25, muPct: 0.98, whiff: 0.167, xc: 0.288, gb: 0.57, bip: 128 },
    { name: "Payton Tolle", id: 801139, n: 517, stuff: 43.6, stuffPct: 0.77, c: 0.65, muPct: 0.64, whiff: 0.138, xc: 0.302, gb: 0.577, bip: 121 },
    { name: "Trevor McDonald", id: 686790, n: 616, stuff: 38.2, stuffPct: 0.36, c: -1.81, muPct: 0.11, whiff: 0.092, xc: 0.305, gb: 0.651, bip: 144 },
    { name: "Braxton Ashcraft", id: 677952, n: 372, stuff: 42.6, stuffPct: 0.72, c: 2.24, muPct: 0.9, whiff: 0.148, xc: 0.306, gb: 0.693, bip: 113 },
  ],

  // ---------------------------------------------------------------- 반례 (counterexamples_2026.csv · summary.json counterexample_summary)
  counter: {
    groups: 630,
    noiseShare: 0.88,
    locationR2: 0.006,
    shareZ: 0.076,
    rhoHitXc: 0.875,
    rows: [
      { name: "Matthew Liberatore", id: 669461, pt: "CU", c: 6.81, bip: 35, xc: 0.45, lo: 0.301, hi: 0.599, exp: 0.346, z: 1.38, xc25: 0.325, bip25: 33 },
      { name: "Tanner Bibee", id: 676440, pt: "SI", c: 6.57, bip: 131, xc: 0.379, lo: 0.313, hi: 0.446, exp: 0.29, z: 2.64, xc25: 0.285, bip25: 101 },
      { name: "Matthew Boyd", id: 571510, pt: "CH", c: 5.12, bip: 128, xc: 0.359, lo: 0.291, hi: 0.428, exp: 0.301, z: 1.67, xc25: 0.312, bip25: 143 },
      { name: "Zack Littell", id: 641793, pt: "FS", c: 4.19, bip: 111, xc: 0.361, lo: 0.287, hi: 0.435, exp: 0.328, z: 0.86, xc25: 0.327, bip25: 177 },
      { name: "Chris Bassitt", id: 605135, pt: "CU", c: 8.26, bip: 66, xc: 0.311, lo: 0.223, hi: 0.398, exp: 0.346, z: -0.8, xc25: 0.269, bip25: 72 },
      { name: "Trevor Rogers", id: 669432, pt: "ST", c: 7.1, bip: 62, xc: 0.295, lo: 0.224, hi: 0.365, exp: 0.305, z: -0.28, xc25: 0.221, bip25: 14 },
      { name: "Michael Wacha", id: 608379, pt: "CH", c: 6.46, bip: 162, xc: 0.271, lo: 0.223, hi: 0.32, exp: 0.292, z: -0.84, xc25: 0.295, bip25: 153 },
    ],
    bibee: { ev: 90.9, la: 7.6 },
  },

  // ---------------------------------------------------------------- 2026 좌표 민감도 (sensitivity_2026_coords*.csv)
  sensitivity: {
    dz: 0.08,
    meanDelta: -0.24,
    sdDelta: 0.44,
    r: 0.999,
    rhoGroup300: 0.9995,
    maxGroupDelta: 1.79,
    rhoWhiff: [0.789, 0.784] as [number, number],
    rhoXc: [-0.154, -0.154] as [number, number],
    wasteChanged: 13773,
    byType: { CU: 0.82, KC: 0.66, FF: -0.37, CH: -0.37, SI: -0.27 },
  },

  // 2026 투수×구종 300구+ 경로 산점도 (chart_paths.json)
  paths: PATHS as PathPoint[],
};

export type Research = typeof RESEARCH;
