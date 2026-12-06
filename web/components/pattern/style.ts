// 볼배합 스타일 수치의 리그 백분위 · 태그 (pattern.json items[].st)
import { STYLE_KEYS, type PatternFile, type PatternItem, type StyleKey } from "@/lib/pattern";

export type Pctl = Record<StyleKey, (v: number | null | undefined) => number | null>;

/** 스타일 수치별 리그 백분위 함수 (0~100, 같은 값 이하 비율) */
export function stylePctl(data: PatternFile): Pctl {
  const out = {} as Pctl;
  STYLE_KEYS.forEach((k, j) => {
    const vals = data.items.map((it) => it.st?.[j]).filter((v): v is number => typeof v === "number").sort((a, b) => a - b);
    out[k] = (v) => {
      if (v === null || v === undefined || !vals.length) return null;
      let lo = 0, hi = vals.length;
      while (lo < hi) {
        const m = (lo + hi) >> 1;
        if (vals[m] <= v) lo = m + 1;
        else hi = m;
      }
      return Math.round((lo / vals.length) * 100);
    };
  });
  return out;
}

export function styleMedian(data: PatternFile, j: number): number | null {
  const vals = data.items.map((it) => it.st?.[j]).filter((v): v is number => typeof v === "number").sort((a, b) => a - b);
  return vals.length ? vals[Math.floor(vals.length / 2)] : null;
}

/** 스타일 태그 키 (백분위가 극단적인 순, 최대 4개). 사전 t.style.tags[key] */
export function styleTags(it: PatternItem, pc: Pctl): string[] {
  if (!it.st) return [];
  const rules: [StyleKey, number, string, number | null, string | null][] = [
    // [수치, st 위치, 높음 태그, 낮음 기준(%ile 이하), 낮음 태그]
    ["fb", 0, "fbHi", 30, "fbLo"],
    ["zone", 1, "zoneHi", 30, "zoneLo"],
    ["fps", 2, "fpsHi", 20, "fpsLo"],
    ["chase", 3, "chaseHi", null, null],
    ["whiff", 4, "whiffHi", 25, "whiffLo"],
  ];
  const tags: [string, number][] = [];
  for (const [k, j, hiTag, loCut, loTag] of rules) {
    const p = pc[k](it.st[j] as number | null);
    if (p === null) continue;
    if (p >= 70) tags.push([hiTag, p - 50]);
    else if (loCut !== null && loTag && p <= loCut) tags.push([loTag, 50 - p]);
  }
  return tags
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([t]) => t);
}
