"use client";
import { Section, pct } from "@/components/Panels";
import type { PatternFile, PatternItem } from "@/lib/pattern";
import { useT } from "@/lib/i18n";

type List = { key: string; get: (it: PatternItem) => number | null | undefined; desc: boolean; show: (v: number, it: PatternItem) => string };

/** 투수를 고르기 전 : 리그 순위 카드 (배합 지표별 상위 10) */
export default function RankCards({ data, onPick }: { data: PatternFile; onPick: (id: number) => void }) {
  const t = useT().pattern;
  const kinds = (_v: number, it: PatternItem) => t.types(it.pr[3]);
  const lists: List[] = [
    { key: "hard", get: (it) => it.pr[2], desc: false, show: kinds },
    { key: "easy", get: (it) => it.pr[2], desc: true, show: kinds },
    { key: "fbHi", get: (it) => it.st?.[0] as number | null | undefined, desc: true, show: (v) => pct(v, 0) },
    { key: "fbLo", get: (it) => (typeof it.st?.[0] === "number" ? 1 - (it.st[0] as number) : null), desc: true, show: (v) => pct(v, 0) },
    { key: "chase", get: (it) => it.st?.[3] as number | null | undefined, desc: true, show: (v) => pct(v, 1) },
    { key: "fps", get: (it) => it.st?.[2] as number | null | undefined, desc: true, show: (v) => pct(v, 1) },
  ];
  const ranked = lists
    .map((l) => ({
      l,
      top: data.items
        .map((it) => [it, l.get(it)] as const)
        .filter((x): x is readonly [PatternItem, number] => typeof x[1] === "number")
        .sort((a, b) => (l.desc ? b[1] - a[1] : a[1] - b[1]))
        .slice(0, 10),
    }))
    .filter((x) => x.top.length > 0);

  return (
    <Section title={t.rank.title} sub={t.rank.sub}>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {ranked.map(({ l, top }) => (
          <section key={l.key} className="rounded-2xl bg-surface-2 px-4 py-4 min-w-0">
            <h3 className="text-[15px] font-bold text-ink">{t.rank[l.key]}</h3>
            <ol className="mt-3 flex flex-col">
              {top.map(([it, v], r) => (
                <li key={it.id} className="flex items-center gap-3 py-1.5 text-sm">
                  <span className="w-5 text-right text-muted tnum shrink-0">{r + 1}</span>
                  <button className="flex-1 min-w-0 truncate text-left font-medium text-ink hover:underline underline-offset-2" onClick={() => onPick(it.id)}>
                    {it.name}
                  </button>
                  <span className="text-ink-2 tnum shrink-0">{l.show(v, it)}</span>
                </li>
              ))}
            </ol>
          </section>
        ))}
      </div>
    </Section>
  );
}
