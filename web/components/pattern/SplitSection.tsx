"use client";
import { useEffect, useMemo, useState } from "react";
import { LoadingBlock, Section, Toggle, pct } from "@/components/Panels";
import { loadPitches } from "@/lib/data";
import { pitchColor, useDarkMode } from "@/lib/colors";
import { type Change, MIN_ROW, SPLIT_TABS, type SplitRow, type SplitTab, buildSplits, changes } from "@/lib/patternSplits";
import type { PitcherFile, Pitch } from "@/lib/types";
import { useT } from "@/lib/i18n";

const xw3 = (x: number | null) => (x === null ? "-" : x.toFixed(3).replace(/^0/, ""));

/** 상황별 배합 : 주자 / 타자 손 / 타순 바퀴 / 타자 유형 / 볼카운트 */
export default function SplitSection({ season, pitcherId, bt }: { season: number; pitcherId: number; bt: Record<string, number> | undefined }) {
  const tt = useT();
  const t = tt.pattern.splits;
  const dark = useDarkMode();
  const [loaded, setLoaded] = useState<{ key: string; d: { file: PitcherFile; pitches: Pitch[] } | null } | null>(null);
  const key = `${season}:${pitcherId}`;
  useEffect(() => {
    let alive = true;
    loadPitches(season, pitcherId)
      .then((d) => alive && setLoaded({ key, d }))
      .catch(() => alive && setLoaded({ key, d: null }));
    return () => {
      alive = false;
    };
  }, [season, pitcherId, key]);
  const d = loaded?.key === key ? loaded.d : undefined;
  const tables = useMemo(() => (d ? buildSplits(d.file, d.pitches, bt) : []), [d, bt]);
  const [tab, setTab] = useState<SplitTab>("runners");
  const cur = tables.find((x) => x.tab === tab) ?? tables[0];
  const label = (k: string) => (cur?.tab === "count" && k !== "all" ? tt.countStates[k] : t.rows[k]);
  const ptName = (pt: string) => tt.pattern.pt[pt] ?? pt;
  const pts = d?.file.pitchTypes ?? [];
  const used = cur ? pts.filter((pt) => cur.rows.some((r) => r.mix.some((m) => m.pt === pt))) : [];

  const sentence = (c: Change) => {
    const sit = label(c.row);
    const base = label(cur!.base.key);
    const up = c.b > c.a;
    if (c.kind === "mix") return t.changeMix(sit, ptName(c.pt), pct(c.a, 0), pct(c.b, 0), base, up);
    if (c.kind === "zone") return t.changeZone(sit, pct(c.a, 0), pct(c.b, 0), base, up);
    return t.changeXw(sit, xw3(c.a), xw3(c.b), base, up);
  };

  const opts = SPLIT_TABS.filter((k) => tables.some((x) => x.tab === k)).map((k) => [k, t.tabs[k]] as [SplitTab, string]);
  return (
    <Section title={t.title} sub={t.sub}>
      {d === undefined ? (
        <LoadingBlock label={t.loading} rows={3} />
      ) : d === null || !cur ? (
        <p className="text-sm text-muted">{t.error}</p>
      ) : (
        <div className="flex flex-col gap-4">
          <div className="overflow-x-auto -mx-1 px-1">
            <div className="inline-flex">
              <Toggle value={cur.tab} options={opts} onChange={setTab} label={t.title} />
            </div>
          </div>

          <ChangeList items={changes(cur).map(sentence)} none={t.none} />

          <div className="flex flex-wrap gap-x-3 gap-y-1.5 text-xs text-ink-2">
            {used.map((pt) => (
              <span key={pt} className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full" style={{ background: pitchColor(pts, pt, dark) }} />
                {ptName(pt)}
              </span>
            ))}
          </div>

          <ul className="sm:hidden flex flex-col divide-y divide-[var(--grid)]">
            {cur.rows.map((r) => (
              <MobileRow key={r.key} r={r} label={label(r.key)} pts={pts} dark={dark} ptName={ptName} />
            ))}
          </ul>
          <div className="hidden sm:block overflow-x-auto -mx-5 px-5">
            <table className="w-full min-w-[640px] text-sm tnum">
              <thead>
                <tr className="text-xs text-muted border-b border-line">
                  <th className="text-left py-2 font-normal w-[128px]">{""}</th>
                  <th className="text-left py-2 font-normal">{t.cols.mix}</th>
                  <th className="text-right py-2 pl-4 font-normal">{t.cols.zone}</th>
                  <th className="text-right py-2 pl-4 font-normal">{t.cols.fps}</th>
                  <th className="text-right py-2 pl-4 font-normal">{t.cols.whiff}</th>
                  <th className="text-right py-2 pl-4 font-normal">{t.cols.xw}</th>
                </tr>
              </thead>
              <tbody>
                {cur.rows.map((r) => (
                  <Row key={r.key} r={r} label={label(r.key)} pts={pts} dark={dark} ptName={ptName} />
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex flex-col gap-1 text-[11px] text-muted leading-relaxed">
            {t.notes[cur.tab] && <p>{t.notes[cur.tab]}</p>}
            <p>{t.xwNote}</p>
          </div>
        </div>
      )}
    </Section>
  );
}

function ChangeList({ items, none }: { items: string[]; none: string }) {
  if (!items.length) return <p className="text-[13px] text-muted">{none}</p>;
  return (
    <ul className="flex flex-col gap-1.5 rounded-2xl bg-surface-2 px-4 py-3 text-[14px] text-ink leading-relaxed">
      {items.map((s) => (
        <li key={s}>{s}</li>
      ))}
    </ul>
  );
}

function MixBar({ r, pts, dark, ptName }: { r: SplitRow; pts: string[]; dark: boolean; ptName: (pt: string) => string }) {
  return (
    <span className="flex h-6 gap-[2px] rounded-md overflow-hidden" role="img" aria-label={r.mix.map((m) => `${ptName(m.pt)} ${pct(m.share, 0)}`).join(", ")}>
      {r.mix.map((m) => (
        <span
          key={m.pt}
          className="flex items-center justify-center text-[11px] font-semibold text-white overflow-hidden"
          style={{ width: `${m.share * 100}%`, background: pitchColor(pts, m.pt, dark) }}
          title={`${ptName(m.pt)} ${pct(m.share, 1)}`}
        >
          {m.share >= 0.12 ? `${Math.round(m.share * 100)}%` : ""}
        </span>
      ))}
    </span>
  );
}

function MobileRow({ r, label, pts, dark, ptName }: { r: SplitRow; label: string; pts: string[]; dark: boolean; ptName: (pt: string) => string }) {
  const t = useT().pattern.splits;
  const small = r.n < MIN_ROW;
  const cells: [string, string, string?][] = [
    [t.cols.zone, pct(r.zone, 0)],
    [t.cols.fps, pct(r.fps, 0)],
    [t.cols.whiff, pct(r.whiff, 0)],
    [t.cols.xw, xw3(r.xwoba), t.paN(r.pa)],
  ];
  return (
    <li className={`py-3.5 flex flex-col gap-2.5 tnum ${small ? "opacity-50" : ""}`}>
      <div className="flex items-baseline justify-between gap-3">
        <span className="font-semibold text-ink">{label}</span>
        <span className="text-[11px] text-muted">
          {t.cols.n} {r.n.toLocaleString()}
          {small && ` · ${t.small}`}
        </span>
      </div>
      <MixBar r={r} pts={pts} dark={dark} ptName={ptName} />
      <dl className="grid grid-cols-4 gap-2">
        {cells.map(([k, v, sub]) => (
          <div key={k} className="min-w-0">
            <dt className="text-[11px] text-muted truncate">{k}</dt>
            <dd className="text-[13px] font-semibold text-ink mt-0.5">
              {v}
              {sub && <span className="block text-[10px] font-normal text-muted">{sub}</span>}
            </dd>
          </div>
        ))}
      </dl>
    </li>
  );
}

function Row({ r, label, pts, dark, ptName }: { r: SplitRow; label: string; pts: string[]; dark: boolean; ptName: (pt: string) => string }) {
  const t = useT().pattern.splits;
  const small = r.n < MIN_ROW;
  return (
    <tr className={`border-b border-grid last:border-0 ${small ? "opacity-50" : ""}`}>
      <td className="py-3 pr-3 align-middle">
        <span className="block font-semibold text-ink">{label}</span>
        <span className="block text-[11px] text-muted mt-0.5">
          {r.n.toLocaleString()}
          {small && ` · ${t.small}`}
        </span>
      </td>
      <td className="py-3 align-middle min-w-[220px]">
        <MixBar r={r} pts={pts} dark={dark} ptName={ptName} />
      </td>
      <td className="text-right py-3 pl-4 text-ink-2">{pct(r.zone, 0)}</td>
      <td className="text-right py-3 pl-4 text-ink-2" title={`${r.fpsN}`}>
        {pct(r.fps, 0)}
      </td>
      <td className="text-right py-3 pl-4 text-ink-2">{pct(r.whiff, 0)}</td>
      <td className="text-right py-3 pl-4">
        <span className="block font-semibold text-ink">{xw3(r.xwoba)}</span>
        <span className="block text-[11px] text-muted">{t.paN(r.pa)}</span>
      </td>
    </tr>
  );
}
