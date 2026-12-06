// 볼배합 페이지 : 상황별 배합 (투수 파일 p/{id}.json.gz 의 정규시즌 투구로 계산)
import { COUNT_STATES, stats } from "./analysis";
import type { Pitch, PitcherFile } from "./types";

export type SplitTab = "runners" | "hand" | "tto" | "btype" | "count";
export const SPLIT_TABS: SplitTab[] = ["runners", "hand", "tto", "btype", "count"];

export interface SplitRow {
  key: string; // 화면 이름은 사전 t.splits.rows[key] (count 탭은 t.countStates)
  n: number;
  mix: { pt: string; share: number }[]; // 투수 구종 순서
  zone: number | null;
  fps: number | null; // 초구(0-0) 가운데 볼이 아닌 비율
  fpsN: number;
  whiff: number | null;
  xwoba: number | null;
  pa: number; // 피xwOBA 분모 (타석 종료)
}

export interface SplitTable {
  tab: SplitTab;
  base: SplitRow; // 변화 문장 비교 기준 (count 탭 = 전체)
  rows: SplitRow[];
}

/** 같은 경기에서 같은 타자를 몇 번째 만났는지 (1, 2, 3 = 3번째 이상), pas 인덱스별 */
function timesThrough(file: PitcherFile): number[] {
  const order = file.pas.map((_, i) => i).sort((a, b) => file.pas[a].g - file.pas[b].g || file.pas[a].ab - file.pas[b].ab);
  const seen = new Map<string, number>();
  const out = new Array<number>(file.pas.length).fill(1);
  for (const i of order) {
    const k = `${file.pas[i].g}:${file.pas[i].bat}`;
    const c = (seen.get(k) ?? 0) + 1;
    seen.set(k, c);
    out[i] = Math.min(3, c);
  }
  return out;
}

function row(key: string, ps: Pitch[], pitchTypes: string[]): SplitRow {
  const s = stats(ps);
  const by = new Map<string, number>();
  for (const p of ps) by.set(p.pt, (by.get(p.pt) ?? 0) + 1);
  const first = ps.filter((p) => p.b === 0 && p.k === 0);
  const fpsHit = first.filter((p) => p.r !== 0 && p.r !== 9).length;
  const xw = ps.filter((p) => p.xw !== null);
  return {
    key,
    n: ps.length,
    mix: pitchTypes.filter((pt) => by.has(pt)).map((pt) => ({ pt, share: by.get(pt)! / ps.length })),
    zone: s.zonePct,
    fps: first.length ? fpsHit / first.length : null,
    fpsN: first.length,
    whiff: s.whiff,
    xwoba: xw.length ? xw.reduce((a, p) => a + (p.xw as number), 0) / xw.length : null,
    pa: xw.length,
  };
}

/** 정규시즌 투구만. bt 가 없으면 타자 유형 탭은 빠진다 */
export function buildSplits(file: PitcherFile, pitches: Pitch[], bt: Record<string, number> | undefined): SplitTable[] {
  const ps = pitches.filter((p) => p.gt === 0);
  const pts = file.pitchTypes;
  const pa = (p: Pitch) => (p.pai >= 0 ? file.pas[p.pai] : undefined);
  const tto = timesThrough(file);
  const all = row("all", ps, pts);
  const out: SplitTable[] = [];

  const withPa = ps.filter((p) => pa(p));
  const empty = row("empty", withPa.filter((p) => pa(p)!.on === 0), pts);
  out.push({ tab: "runners", base: empty, rows: [empty, row("on", withPa.filter((p) => pa(p)!.on !== 0), pts), row("risp", withPa.filter((p) => (pa(p)!.on & 6) !== 0), pts)] });

  const rhb = row("rhb", ps.filter((p) => !p.lhb), pts);
  out.push({ tab: "hand", base: rhb, rows: [rhb, row("lhb", ps.filter((p) => p.lhb), pts)] });

  const t1 = row("t1", withPa.filter((p) => tto[p.pai] === 1), pts);
  out.push({ tab: "tto", base: t1, rows: [t1, row("t2", withPa.filter((p) => tto[p.pai] === 2), pts), row("t3", withPa.filter((p) => tto[p.pai] === 3), pts)] });

  if (bt && Object.keys(bt).length) {
    const kind = (p: Pitch) => bt[String(file.batters[pa(p)!.bat]?.[0])];
    const pat = row("pat", withPa.filter((p) => kind(p) === 0), pts);
    out.push({ tab: "btype", base: pat, rows: [row("agg", withPa.filter((p) => kind(p) === 2), pts), row("mid", withPa.filter((p) => kind(p) === 1), pts), pat] });
  }

  out.push({ tab: "count", base: all, rows: COUNT_STATES.map((c) => row(c.key, ps.filter(c.test), pts)) });
  return out;
}

export const MIN_ROW = 100; // 이보다 적으면 흐리게 + "표본 적음"
const MIN_CMP = 150; // 변화 문장 : 두 상황 모두 이 이상
const MIN_PA = 80; // 피xwOBA 문장 : 두 상황 모두 이 이상 타석

export type Change =
  | { kind: "mix"; row: string; pt: string; a: number; b: number }
  | { kind: "xw"; row: string; a: number; b: number }
  | { kind: "zone"; row: string; a: number; b: number };

/** 기준 대비 가장 크게 달라진 점 (최대 3개). 크기 = 비율 %p, 피xwOBA 는 40포인트를 5%p 와 같게 */
export function changes(t: SplitTable, max = 3): Change[] {
  const res: (Change & { w: number })[] = [];
  const base = t.base;
  if (base.n < MIN_CMP) return [];
  for (const r of t.rows) {
    if (r === base || r.n < MIN_CMP) continue;
    const pts = new Set([...base.mix.map((m) => m.pt), ...r.mix.map((m) => m.pt)]);
    for (const pt of pts) {
      const a = base.mix.find((m) => m.pt === pt)?.share ?? 0;
      const b = r.mix.find((m) => m.pt === pt)?.share ?? 0;
      if (Math.abs(b - a) >= 0.05) res.push({ kind: "mix", row: r.key, pt, a, b, w: Math.abs(b - a) });
    }
    if (base.zone !== null && r.zone !== null && Math.abs(r.zone - base.zone) >= 0.05) res.push({ kind: "zone", row: r.key, a: base.zone, b: r.zone, w: Math.abs(r.zone - base.zone) });
    if (base.xwoba !== null && r.xwoba !== null && base.pa >= MIN_PA && r.pa >= MIN_PA && Math.abs(r.xwoba - base.xwoba) >= 0.04)
      res.push({ kind: "xw", row: r.key, a: base.xwoba, b: r.xwoba, w: (Math.abs(r.xwoba - base.xwoba) / 0.04) * 0.05 });
  }
  return res.sort((x, y) => y.w - x.w).slice(0, max);
}
