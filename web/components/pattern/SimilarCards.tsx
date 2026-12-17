"use client";
import Link from "next/link";
import { Section, StuffBadge } from "@/components/Panels";
import { PlayerPhoto } from "@/components/Avatar";
import Icon from "@/components/Icon";
import { derived } from "@/components/SeasonStatsCard";
import { ctxHref } from "@/lib/appState";
import { STYLE_KEYS, type PatternFile, type PatternItem } from "@/lib/pattern";
import type { SeasonStats } from "@/lib/types";
import { useT } from "@/lib/i18n";
import type { Pctl } from "./style";
import { SHOW_SIMILAR } from "@/lib/features";

/** 배합이 닮은 투수 : 기준(본인) + 순위 카드 10장, 정규시즌 공식 기록과 구위 */
export default function SimilarCards({
  data,
  it,
  stats,
  stuff,
  pc,
  season,
  onPick,
}: {
  data: PatternFile;
  it: PatternItem;
  stats: SeasonStats | null | undefined;
  stuff: Map<number, number | null>;
  pc: Pctl;
  season: number;
  onPick: (id: number) => void;
}) {
  const tt = useT();
  const t = tt.pattern;

  /** 비슷한 점 한 줄 : 공통 주력 구종(상위 3 교집합) + 백분위가 가장 가까운 스타일 수치 */
  const alike = (o: PatternItem) => {
    const parts: string[] = [];
    if (it.mix && o.mix) {
      const mine = it.mix.slice(0, 3).map(([p]) => p);
      const common = o.mix.slice(0, 3).map(([p]) => p).filter((p) => mine.includes(p));
      if (common.length) parts.push(t.simCommon(common.map((p) => t.pt[p] ?? p).join("·")));
    }
    if (it.st && o.st) {
      let best: [number, string] | null = null;
      STYLE_KEYS.forEach((k, j) => {
        const a = pc[k](it.st![j] as number | null), b = pc[k](o.st![j] as number | null);
        if (a === null || b === null) return;
        const d = Math.abs(a - b);
        if (!best || d < best[0]) best = [d, t.style.labels[k]];
      });
      if (best) parts.push(t.simClose((best as [number, string])[1]));
    }
    return parts.join(", ");
  };

  const cards: { o: PatternItem; rank: number | null; sim: number | null }[] = [
    { o: it, rank: null, sim: null },
    ...it.sim.map(([j, s], r) => ({ o: data.items[j], rank: r + 1, sim: s })),
  ];

  return (
    <Section title={t.similar} sub={t.similarSub}>
      <ol className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {cards.map(({ o, rank, sim }) => {
          const line = stats?.players[String(o.id)]?.R;
          const dv = line ? derived(line, stats!.fip.R) : null;
          const me = rank === null;
          return (
            <li key={o.id} className={`rounded-2xl px-4 py-4 flex flex-col gap-3 min-w-0 ${me ? "bg-accent-soft" : "bg-surface-2"}`}>
              <div className="flex items-center gap-3 min-w-0">
                <span className={`w-7 text-center shrink-0 text-[13px] font-bold ${me ? "text-accent-ink" : "text-muted"} tnum`}>{me ? t.simMe : rank}</span>
                <PlayerPhoto id={o.id} name={o.name} size={36} />
                <div className="min-w-0 flex-1">
                  {me ? (
                    <span className="block font-bold text-ink truncate">{o.name}</span>
                  ) : (
                    <button className="block font-bold text-ink truncate hover:underline underline-offset-2 text-left max-w-full" onClick={() => onPick(o.id)} title={t.simOpen}>
                      {o.name}
                    </button>
                  )}
                  <span className="block text-xs text-muted">{tt.common.throws(o.hand)}</span>
                </div>
                {sim !== null && <span className="text-xs text-ink-2 tnum shrink-0">{t.simPct(Math.round(sim * 100))}</span>}
              </div>
              {!me && <p className="text-[13px] text-ink-2 leading-snug min-h-[1.25rem]">{alike(o)}</p>}
              <dl className="grid grid-cols-6 gap-x-2 items-start">
                <div className="col-span-1 min-w-0">
                  <dt className="text-[11px] text-muted">{t.simStuff}</dt>
                  <dd className="mt-0.5">
                    <StuffBadge v={stuff.get(o.id)} size="sm" />
                  </dd>
                </div>
                {dv ? (
                  (
                    [
                      [t.simStats.ip, dv.ip],
                      [t.simStats.era, dv.era],
                      [t.simStats.fip, dv.fip],
                      [t.simStats.k, dv.kPct],
                      [t.simStats.bb, dv.bbPct],
                    ] as [string, string][]
                  ).map(([k, v]) => (
                    <div key={k} className="min-w-0 text-right">
                      <dt className="text-[11px] text-muted">{k}</dt>
                      <dd className="text-[13px] font-semibold text-ink tnum mt-1 whitespace-nowrap">{v}</dd>
                    </div>
                  ))
                ) : (
                  <p className="col-span-5 text-right text-xs text-muted">{stats === undefined ? "" : t.simNoStats}</p>
                )}
              </dl>
              {SHOW_SIMILAR && me && (
                <Link href={ctxHref("/similar", { season, pitcher: o.id })} className="inline-flex items-center gap-1 text-xs text-accent hover:underline underline-offset-2">
                  {t.stuffLink}
                  <Icon name="arrowRight" size={12} />
                </Link>
              )}
            </li>
          );
        })}
      </ol>
    </Section>
  );
}
