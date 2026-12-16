// /research 수치. 출처 = experiments/sabr_validation.py -> outputs/sabr/ (2026-12-16 실행, 정규시즌, waste 제외, seed 42)
// 문구는 i18n research. 수치를 바꾸면 outputs/sabr CSV 와 같은지 확인한다

export interface LeaderRow {
  name: string;
  id: number;
  pt: string;
  n: number;
  stuff: number;
  w: number; // 헛스윙 경로 (점수 단위, 기준 점수 대비)
  c: number; // 약한 타구 경로
  whiff: number;
  xwobacon: number;
}

type Trio = { chin: number; lgbm: number; hof: number };

export const RESEARCH = {
  published: "2026-12-17",
  launched: "2026-10-03",
  // 점수 대상 정규시즌 투구 수 (waste 제외)
  pitches: { y2024: 626000, y2025: 630717, y2026: 613643 },
  // V1 : 2026 표본 밖, 투수×구종 100구+, Spearman ρ (metrics_validity.csv)
  validityGroups2026: 1991,
  validity2026: {
    chin: { whiff: 0.768, xwobacon: -0.15 },
    lgbm: { whiff: 0.748, xwobacon: -0.184 },
    hof: { whiff: 0.732, xwobacon: -0.193 },
  },
  // 2026 Δρ (whiff%) 투수 군집 bootstrap 1000 : [평균, 2.5%, 97.5%] (metrics_validity_delta_2026.csv)
  delta: { lgbm: [0.02, 0.006, 0.032], hof: [0.035, 0.021, 0.049] } as Record<"lgbm" | "hof", [number, number, number]>,
  // V2 · V3 (metrics_stability_predictive.csv)
  stabilityGroups: [1181, 1230] as [number, number],
  stability: {
    y2425: { chin: 0.952, lgbm: 0.94, hof: 0.937, whiff: 0.794 },
    y2526: { chin: 0.942, lgbm: 0.933, hof: 0.931, whiff: 0.801 },
  } as Record<"y2425" | "y2526", Trio & { whiff: number }>,
  predictive: {
    y2425: { chin: 0.816, lgbm: 0.76, hof: 0.741, whiff: 0.805 },
    y2526: { chin: 0.791, lgbm: 0.772, hof: 0.758, whiff: 0.803 },
  } as Record<"y2425" | "y2526", Trio & { whiff: number }>,
  // V4 : 2026 반분 신뢰도, 구종 평균을 뺀 값 (metrics_split_half_2026.csv, within_pitch_type = True)
  splitHalf: { stuffR: 0.974, stuffN: 4.6, whiffR: 0.477, whiffN: 89.1, groups: 1864 },
  // 경로 타당성 (summary.json) : 2026 투수×구종 300구+. w = ρ(헛스윙 경로, whiff%), c = ρ(타구 경로, xwOBAcon)
  pathValidity: { groups: 655, w: 0.862, c: -0.342 },
  // 2026 투수×구종 300구+ 상위 10 (leaders_whiff_path_2026.csv · leaders_contact_path_2026.csv)
  leadersWhiff: [
    { name: "Nolan McLean", id: 690997, pt: "CU", n: 329, stuff: 71.0, w: 26.3, c: -4.7, whiff: 0.348, xwobacon: 0.299 },
    { name: "Max Meyer", id: 676974, pt: "SL", n: 410, stuff: 70.5, w: 24.8, c: -3.7, whiff: 0.366, xwobacon: 0.346 },
    { name: "Max Meyer", id: 676974, pt: "ST", n: 431, stuff: 69.5, w: 22.9, c: -2.8, whiff: 0.341, xwobacon: 0.38 },
    { name: "Logan Gilbert", id: 669302, pt: "FS", n: 301, stuff: 73.9, w: 21.4, c: 3.1, whiff: 0.411, xwobacon: 0.31 },
    { name: "Erik Miller", id: 669062, pt: "SL", n: 303, stuff: 71.7, w: 21.3, c: 0.9, whiff: 0.522, xwobacon: 0.362 },
    { name: "Andrew Alvarez", id: 674841, pt: "SL", n: 303, stuff: 70.1, w: 20.8, c: -0.1, whiff: 0.354, xwobacon: 0.414 },
    { name: "Mason Miller", id: 695243, pt: "SL", n: 492, stuff: 72.9, w: 19.9, c: 3.5, whiff: 0.551, xwobacon: 0.228 },
    { name: "Jeff Hoffman", id: 656546, pt: "SL", n: 439, stuff: 68.4, w: 18.8, c: 0.1, whiff: 0.475, xwobacon: 0.372 },
    { name: "Dustin May", id: 669160, pt: "ST", n: 343, stuff: 64.1, w: 17.0, c: -2.4, whiff: 0.272, xwobacon: 0.425 },
    { name: "José Soriano", id: 667755, pt: "KC", n: 625, stuff: 67.5, w: 16.7, c: 1.4, whiff: 0.404, xwobacon: 0.417 },
  ] as LeaderRow[],
  leadersContact: [
    { name: "Chris Bassitt", id: 605135, pt: "CU", n: 316, stuff: 68.9, w: 11.2, c: 8.3, whiff: 0.29, xwobacon: 0.311 },
    { name: "Trey Yesavage", id: 702056, pt: "FS", n: 321, stuff: 73.8, w: 16.4, c: 8.0, whiff: 0.388, xwobacon: 0.309 },
    { name: "Trevor Rogers", id: 669432, pt: "ST", n: 330, stuff: 63.9, w: 7.4, c: 7.1, whiff: 0.312, xwobacon: 0.295 },
    { name: "Matthew Liberatore", id: 669461, pt: "CU", n: 346, stuff: 69.7, w: 13.4, c: 6.8, whiff: 0.372, xwobacon: 0.45 },
    { name: "Tanner Bibee", id: 676440, pt: "SI", n: 574, stuff: 47.5, w: -8.5, c: 6.6, whiff: 0.141, xwobacon: 0.379 },
    { name: "Michael Wacha", id: 608379, pt: "CH", n: 665, stuff: 63.6, w: 7.7, c: 6.5, whiff: 0.252, xwobacon: 0.271 },
    { name: "Landen Roupp", id: 694738, pt: "CU", n: 612, stuff: 64.7, w: 9.2, c: 6.0, whiff: 0.326, xwobacon: 0.319 },
    { name: "Freddy Peralta", id: 642547, pt: "CH", n: 547, stuff: 60.5, w: 5.2, c: 5.9, whiff: 0.26, xwobacon: 0.306 },
    { name: "Taylor Rogers", id: 573124, pt: "ST", n: 476, stuff: 61.0, w: 6.3, c: 5.3, whiff: 0.202, xwobacon: 0.296 },
    { name: "Sean Newcomb", id: 656794, pt: "SV", n: 386, stuff: 68.4, w: 13.8, c: 5.1, whiff: 0.305, xwobacon: 0.34 },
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
  // 구종별 평균 구위 2026 (by_pitch_type.csv)
  byPitchType: { CU: { chin: 58.4, lgbm: 55.2 }, SI: { chin: 39.7, lgbm: 43.2, w: -9.7, c: 0.0 } },
};

export type Research = typeof RESEARCH;
