"use client";
import { useMemo } from "react";
import { Section } from "@/components/Panels";
import { divergingPole, useDarkMode } from "@/lib/colors";
import { fmtSigned, scored } from "@/lib/explain";
import { groupNames, useT } from "@/lib/i18n";
import type { Dict } from "@/lib/i18n/ko";
import type { ExplainPitch, LeagueExplain, LeagueNative, NativeSummary } from "@/lib/types";
import { useChartWidth } from "@/lib/useWidth";

// ---------------------------------------------------------------------------
// CHIN 고유 분해 (CHIN-XAI) 화면 : 헛스윙 / 타구 억제 경로, 단독 / 조합 효과, 요인 조합 (그룹 단위 LIC)
// 값은 모두 점수 단위 (export 가 투구마다 같은 비례 계수로 환산). 요인 기여(LFC) = 단독 + 조합 = 헛스윙 경로 + 타구 억제 경로
// ---------------------------------------------------------------------------

export interface NativeMean {
  n: number;
  lfc: number[];
  main: number[];
  whiff: number[];
  sets: Map<number, number>; // 집합 id -> 평균 (공마다 상위 3개만 있는 값의 평균)
  rest: number; // 나머지 조합 합 평균
}

/** 투구 묶음의 평균 고유 분해 (점수 있는 공만) */
export function nativeMean(ps: ExplainPitch[], nG: number): NativeMean | null {
  const xs = scored(ps).filter((p) => p.n);
  if (!xs.length) return null;
  const z = () => new Array(nG).fill(0);
  const m = { n: xs.length, lfc: z(), main: z(), whiff: z(), sets: new Map<number, number>(), rest: 0 };
  for (const p of xs) {
    for (let j = 0; j < nG; j++) {
      m.lfc[j] += p.c![j];
      m.main[j] += p.n!.main[j];
      m.whiff[j] += p.n!.whiff[j];
    }
    for (const t of p.n!.top) m.sets.set(t.set, (m.sets.get(t.set) ?? 0) + t.v);
    m.rest += p.n!.rest;
  }
  const k = 1 / xs.length;
  return { n: xs.length, lfc: m.lfc.map((v) => v * k), main: m.main.map((v) => v * k), whiff: m.whiff.map((v) => v * k), sets: new Map([...m.sets].map(([s, v]) => [s, v * k])), rest: m.rest * k };
}

/** 같은 구종 구성의 리그 평균 (각 공을 자기 구종 리그 평균으로 바꿔 평균) */
export function nativeLeagueMix(ps: ExplainPitch[], nat: LeagueNative): NativeSummary | null {
  const xs = scored(ps).filter((p) => nat.pitchTypes[p.pt]);
  if (!xs.length) return null;
  const first = nat.pitchTypes[xs[0].pt];
  const acc = { main: first.main.map(() => 0), whiff: first.whiff.map(() => 0), setMean: first.setMean.map(() => 0), setAbs: first.setAbs.map(() => 0) };
  for (const p of xs) {
    const s = nat.pitchTypes[p.pt];
    (["main", "whiff", "setMean", "setAbs"] as const).forEach((k) => s[k].forEach((v, j) => (acc[k][j] += v ?? 0)));
  }
  const k = 1 / xs.length;
  return { n: xs.length, main: acc.main.map((v) => v * k), whiff: acc.whiff.map((v) => v * k), setMean: acc.setMean.map((v) => v * k), setAbs: acc.setAbs.map((v) => v * k) };
}

/** 조합 이름 : 요인 그룹 번호 -> 화면 언어의 그룹 이름 (길이 1 = 그룹 내부 조합) */
export function setLabel(nat: LeagueNative, s: number, names: string[], t: Dict) {
  const gs = nat.setGroups[s] ?? [];
  return gs.length === 1 ? t.explain.native.within(names[gs[0]]) : gs.map((g) => names[g]).join(" × ");
}

/** 요인별 두 성분 막대 (행마다 두 줄). 색 = 부호 (빨강 + / 파랑 −, 요인 기여와 같음), 진한 막대 = 첫 성분 · 옅은 테두리 막대 = 둘째 성분 */
export function SplitBars({ groups, a, b, labels }: { groups: string[]; a: number[]; b: number[]; labels: [string, string] }) {
  const dark = useDarkMode();
  const t = useT().explain.native;
  const [box, W] = useChartWidth();
  const D = Math.max(1, Math.ceil(Math.max(...a.map(Math.abs), ...b.map(Math.abs)) + 0.5));
  const L = W < 400 ? 104 : 136, R = 44, RH = 34, T = 6, BH = 11;
  const H = T + groups.length * RH + 22;
  const x = (v: number) => L + ((Math.max(-D, Math.min(D, v)) + D) / (2 * D)) * (W - L - R);
  const ticks = [-D, -D / 2, 0, D / 2, D];
  const bar = (v: number, y: number, solid: boolean, label: string, g: string) => {
    const x0 = x(0), x1 = x(v);
    const col = divergingPole(v >= 0, dark);
    return (
      <g>
        <rect x={Math.min(x0, x1)} y={y} width={Math.max(1, Math.abs(x1 - x0))} height={BH} rx={3} fill={col} fillOpacity={solid ? 1 : 0.28} stroke={solid ? "none" : col} strokeWidth={1}>
          <title>{`${g} · ${label} ${fmtSigned(v, 2)}`}</title>
        </rect>
        <text x={v >= 0 ? Math.max(x0, x1) + 4 : Math.min(x0, x1) - 4} y={y + BH - 1.5} fontSize={10} fill="var(--ink-2)" textAnchor={v >= 0 ? "start" : "end"} className="tnum">
          {fmtSigned(v, 1)}
        </text>
      </g>
    );
  };
  return (
    <div ref={box} className="flex flex-col gap-2">
      <div className="flex flex-wrap gap-4 text-xs text-ink-2" aria-label={t.legendAria}>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-sm" style={{ background: divergingPole(true, dark) }} />
          <span className="w-3 h-3 rounded-sm -ml-1" style={{ background: divergingPole(false, dark) }} />
          {labels[0]}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-3 rounded-sm border" style={{ borderColor: divergingPole(true, dark), background: `${divergingPole(true, dark)}47` }} />
          <span className="w-3 h-3 rounded-sm border -ml-1" style={{ borderColor: divergingPole(false, dark), background: `${divergingPole(false, dark)}47` }} />
          {labels[1]}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img" aria-label={t.barsAria(labels[0], labels[1])}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={T} y2={H - 20} stroke={v === 0 ? "var(--axis)" : "var(--grid)"} />
            <text x={x(v)} y={H - 6} fontSize={10} fill="var(--muted)" textAnchor="middle" className="tnum">
              {fmtSigned(v, Number.isInteger(v) ? 0 : 1)}
            </text>
          </g>
        ))}
        {groups.map((g, i) => {
          const y = T + i * RH;
          return (
            <g key={g}>
              <text x={L - 8} y={y + RH / 2 + 4} fontSize={12} fill="var(--ink-2)" textAnchor="end">
                {g}
              </text>
              {bar(a[i], y + 5, true, labels[0], g)}
              {bar(b[i], y + 5 + BH + 2, false, labels[1], g)}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

/** 요인 조합 목록 : 값 막대 + 리그 같은 구종 구성 평균 (점선 눈금) */
export function InteractionList({ items, rest, nat, names }: { items: { set: number; v: number; ref?: number | null }[]; rest?: number | null; nat: LeagueNative; names: string[] }) {
  const tt = useT();
  const t = tt.explain.native;
  const dark = useDarkMode();
  const shown = items.filter((x) => Math.abs(x.v) >= 0.1);
  if (!shown.length) return <p className="text-sm text-muted">{t.interNone}</p>;
  const D = Math.max(1, Math.ceil(Math.max(...shown.map((x) => Math.max(Math.abs(x.v), Math.abs(x.ref ?? 0))))));
  const pct = (v: number) => 50 + (Math.max(-D, Math.min(D, v)) / D) * 50;
  return (
    <ul className="flex flex-col gap-2.5 text-sm">
      {shown.map((x) => (
        <li key={x.set} className="grid grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_3rem] sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_3.5rem] items-center gap-2 sm:gap-3">
          <span className="text-ink-2 text-[13px] sm:text-sm leading-snug break-keep">
            {setLabel(nat, x.set, names, tt)}
          </span>
          <span className="relative h-3">
            <span className="absolute inset-y-0 left-1/2 w-px bg-[var(--axis)]" />
            <span
              className="absolute inset-y-0 rounded-[3px]"
              style={{ left: `${Math.min(50, pct(x.v))}%`, width: `${Math.max(0.5, Math.abs(pct(x.v) - 50))}%`, background: divergingPole(x.v >= 0, dark) }}
            />
            {x.ref != null && (
              <span className="absolute -inset-y-0.5 border-l-[1.5px] border-dashed border-ink" style={{ left: `${pct(x.ref)}%` }} title={tt.explain.refTitle(fmtSigned(x.ref, 1))} />
            )}
          </span>
          <span className="text-right tnum font-medium text-ink">{fmtSigned(x.v, 1)}</span>
        </li>
      ))}
      {rest != null && (
        <li className="grid grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_3rem] sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_3.5rem] items-center gap-2 sm:gap-3 text-muted">
          <span>{t.rest}</span>
          <span />
          <span className="text-right tnum">{fmtSigned(rest, 1)}</span>
        </li>
      )}
    </ul>
  );
}

const sum = (xs: number[]) => xs.reduce((a, v) => a + v, 0);

/** 개요 · 구종 묶음 : 경로 · 단독/조합 · 요인 조합 세 칸 */
export function NativeSections({ ps, lg }: { ps: ExplainPitch[]; lg: LeagueExplain }) {
  const tt = useT();
  const t = tt.explain.native;
  const nat = lg.native!;
  const names = groupNames(tt, lg.groups);
  const m = useMemo(() => nativeMean(ps, lg.groups.length), [ps, lg]);
  const ref = useMemo(() => nativeLeagueMix(ps, nat), [ps, nat]);
  if (!m) return null;
  const contact = m.lfc.map((v, j) => v - m.whiff[j]);
  const inter = m.lfc.map((v, j) => v - m.main[j]);
  const items = [...m.sets].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6).map(([set, v]) => ({ set, v, ref: ref?.setMean[set] ?? null }));
  const shownSum = sum(items.map((x) => x.v));
  return (
    <>
      <div className="grid gap-5 lg:grid-cols-2 items-start">
        <Section title={t.pathTitle} sub={t.pathSub(fmtSigned(sum(m.whiff), 1), fmtSigned(sum(contact), 1))}>
          <SplitBars groups={names} a={m.whiff} b={contact} labels={[t.whiff, t.contact]} />
        </Section>
        <Section title={t.mainTitle} sub={t.mainSub(fmtSigned(sum(m.main), 1), fmtSigned(sum(inter), 1))}>
          <SplitBars groups={names} a={m.main} b={inter} labels={[t.main, t.inter]} />
        </Section>
      </div>
      <Section title={t.interTitle} sub={t.interSub}>
        <InteractionList items={items} rest={sum(inter) - shownSum} nat={nat} names={names} />
      </Section>
    </>
  );
}

/** 투구 1개 : 경로 · 단독/조합 · 상위 3개 조합 */
export function NativePitchDetail({ p, lg }: { p: ExplainPitch; lg: LeagueExplain }) {
  const tt = useT();
  const t = tt.explain.native;
  const nat = lg.native;
  if (!nat || !p.n || !p.c) return null;
  const names = groupNames(tt, lg.groups);
  const contact = p.c.map((v, j) => v - p.n!.whiff[j]);
  const inter = p.c.map((v, j) => v - p.n!.main[j]);
  return (
    <div className="flex flex-col gap-5 border-t border-grid pt-4">
      <div className="flex flex-col gap-1">
        <h3 className="text-sm font-semibold text-ink">{t.pathTitle}</h3>
        <p className="text-xs text-muted">{t.pathSub(fmtSigned(sum(p.n.whiff), 1), fmtSigned(sum(contact), 1))}</p>
      </div>
      <SplitBars groups={names} a={p.n.whiff} b={contact} labels={[t.whiff, t.contact]} />
      <div className="flex flex-col gap-1">
        <h3 className="text-sm font-semibold text-ink">{t.mainTitle}</h3>
        <p className="text-xs text-muted">{t.mainSub(fmtSigned(sum(p.n.main), 1), fmtSigned(sum(inter), 1))}</p>
      </div>
      <SplitBars groups={names} a={p.n.main} b={inter} labels={[t.main, t.inter]} />
      <div className="flex flex-col gap-1">
        <h3 className="text-sm font-semibold text-ink">{t.interTitle}</h3>
        <p className="text-xs text-muted">{t.interPitchSub}</p>
      </div>
      <InteractionList items={p.n.top.map((x) => ({ set: x.set, v: x.v, ref: nat.pitchTypes[p.pt]?.setMean[x.set] ?? null }))} rest={p.n.rest} nat={nat} names={names} />
    </div>
  );
}

/** CHIN 근거 읽는 법 (추가 항목) */
export function ChinCaveatItems() {
  const c = useT().explain.caveats;
  return (
    <>
      {c.chin.map((s) => (
        <li key={s}>{s}</li>
      ))}
    </>
  );
}
