// Pitch Language Lab (/pattern) 데이터 : export_pitch_lang.py -> /data/{season}/pattern.json
// 배열 필드는 용량을 줄이려고 위치로 저장한다 (아래 주석의 순서)

export interface PatternItem {
  id: number;
  name: string;
  hand: "L" | "R";
  n: number; // 정규시즌 투구 수
  g: number; // 경기 수
  xy?: [number, number]; // (화면에서 쓰지 않음) doc2vec 배합 벡터 PCA 2D
  sim: [number, number][]; // [items 위치, 코사인] 패턴 유사 상위 10
  pr: [number | null, number | null, number | null, number]; // [리그 대비 원지수, 구종 구성 보정 지수, 보정 지수 백분위(높을수록 흐름으로 잘 읽힘), 구종 수(5%+)]
  tl: [string, number, number][]; // [MM-DD, 투구 수, 시즌 평균 대비 코사인] 경기 지문
  su: [string, number, number, number][]; // [시퀀스, 횟수, 비중, 자기 구종 비율 대비 lift] 셋업 문법 상위 5
  af: [number | null, number | null, number | null, number | null, number, number] | null; // [헛스윙 뒤 같은 구종, 전체 같은 구종, 유인구 참은 뒤 존 진입, 전체 존 진입, 헛스윙 표본, 참음 표본]
  /** [직구 계열 비율, 존 투구율, 초구 스트라이크율, 체이스 유도율, 헛스윙률, 결정구(삼진 최다 병합 구종), 그 구종의 삼진 비중, 그 구종의 2S 헛스윙률]. 예전 파일에는 없음 */
  st?: [number | null, number | null, number | null, number | null, number | null, string | null, number | null, number | null];
  /** 병합 구종 비율 상위 4 [구종, 비율]. 예전 파일에는 없음 */
  mix?: [string, number][];
}

/** 스타일 수치 5개 (st 앞 5칸) */
export const STYLE_KEYS = ["fb", "zone", "fps", "chase", "whiff"] as const;
export type StyleKey = (typeof STYLE_KEYS)[number];

export interface PatternFile {
  season: number;
  asOf: string;
  trainSeasons: number[];
  trainedAt: string;
  minN: number;
  minG: number;
  items: PatternItem[];
  league: {
    /** 타자 유형 {타자 id: 0 신중 / 1 보통 / 2 적극} (직전 시즌 체이스율 3분위). 직전 시즌이 없거나 예전 파일이면 없음 */
    bt?: Record<string, number>;
    af: { repW: number; rep: number; zT: number; z: number };
    setup: [string, number, number, number][]; // [3구 시퀀스, 마지막 공 스윙 수, 헛스윙률, 같은 구종·카운트 기대 대비 차이]
    flowMed: number | null;
    rawMed: number | null;
  };
}

const cache = new Map<number, Promise<PatternFile>>();

export function loadPattern(season: number): Promise<PatternFile> {
  if (!cache.has(season)) {
    const p = fetch(`/data/${season}/pattern.json`).then((r) => {
      if (!r.ok) throw new Error(`pattern.json ${season} : ${r.status}`);
      return r.json() as Promise<PatternFile>;
    });
    p.catch(() => cache.delete(season));
    cache.set(season, p);
  }
  return cache.get(season)!;
}
