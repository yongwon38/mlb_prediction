// Pitch Language Lab (/pattern) 데이터 : export_pitch_lang.py -> /data/{season}/pattern.json
// 배열 필드는 용량을 줄이려고 위치로 저장한다 (아래 주석의 순서)

export interface PatternItem {
  id: number;
  name: string;
  hand: "L" | "R";
  n: number; // 정규시즌 투구 수
  g: number; // 경기 수
  xy: [number, number]; // 스타일 지도 좌표 (doc2vec 배합 벡터 PCA, 표준화)
  sim: [number, number][]; // [items 위치, 코사인] 패턴 유사 상위 10
  pr: [number | null, number | null, number | null, number]; // [리그 대비 원지수, 구종 구성 보정 지수, 보정 지수 백분위(높을수록 흐름으로 잘 읽힘), 구종 수(5%+)]
  tl: [string, number, number][]; // [MM-DD, 투구 수, 시즌 평균 대비 코사인] 경기 지문
  su: [string, number, number, number][]; // [시퀀스, 횟수, 비중, 자기 구종 비율 대비 lift] 셋업 문법 상위 5
  af: [number | null, number | null, number | null, number | null, number, number] | null; // [헛스윙 뒤 같은 구종, 전체 같은 구종, 유인구 참은 뒤 존 진입, 전체 존 진입, 헛스윙 표본, 참음 표본]
}

export interface PatternFile {
  season: number;
  asOf: string;
  trainSeasons: number[];
  trainedAt: string;
  minN: number;
  minG: number;
  items: PatternItem[];
  league: {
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
