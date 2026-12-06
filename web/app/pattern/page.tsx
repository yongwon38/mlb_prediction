"use client";
import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { EmptyState, LoadingBlock, PctlBar, Section, pct } from "@/components/Panels";
import { SeasonSelect } from "@/components/PageHeader";
import { PlayerPhoto } from "@/components/Avatar";
import Icon from "@/components/Icon";
import { ctxHref, usePageState } from "@/lib/appState";
import { CATEGORICAL, useDarkMode } from "@/lib/colors";
import { type PatternFile, type PatternItem, loadPattern } from "@/lib/pattern";
import { useT } from "@/lib/i18n";

const AXIS = { stroke: "var(--axis)", tick: { fill: "var(--muted)", fontSize: 11 }, tickLine: false };
const TIP = {
  contentStyle: { background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12, color: "var(--ink)" },
  labelStyle: { color: "var(--ink)", fontWeight: 600 },
  itemStyle: { color: "var(--ink-2)" },
};
const f2 = (x: number | null | undefined) => (x === null || x === undefined ? "-" : x.toFixed(2));
const f3 = (x: number | null | undefined) => (x === null || x === undefined ? "-" : x.toFixed(3));

interface MapPoint {
  x: number;
  y: number;
  name: string;
  id: number;
}

/** 지도 점 툴팁 : 투수 이름 */
function MapTip({ active, payload }: { active?: boolean; payload?: { payload: MapPoint }[] }) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  return (
    <div style={TIP.contentStyle} className="px-2.5 py-1.5">
      <span className="font-semibold text-ink">{p.name}</span>
    </div>
  );
}

/** 스타일 지도 : 전체 투수(옅은 회색) · 패턴 유사 10명 · 선택 투수 */
function StyleMap({ data, sel }: { data: PatternFile; sel: number | null }) {
  const dark = useDarkMode();
  const t = useT().pattern;
  const cat = dark ? CATEGORICAL.dark : CATEGORICAL.light;
  const { other, nb, me } = useMemo(() => {
    const pts = data.items.map((it) => ({ x: it.xy[0], y: it.xy[1], name: it.name, id: it.id }));
    const nbIdx = new Set(sel === null ? [] : data.items[sel].sim.map(([j]) => j));
    return {
      other: pts.filter((_, i) => i !== sel && !nbIdx.has(i)),
      nb: pts.filter((_, i) => nbIdx.has(i)),
      me: sel === null ? [] : [pts[sel]],
    };
  }, [data, sel]);
  const ring = "var(--surface)";
  return (
    <div className="h-[340px] sm:h-[420px]">
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 8, right: 12, left: -24, bottom: 0 }}>
          <CartesianGrid stroke="var(--grid)" />
          <XAxis type="number" dataKey="x" {...AXIS} tick={false} axisLine={false} domain={["dataMin - 0.2", "dataMax + 0.2"]} />
          <YAxis type="number" dataKey="y" {...AXIS} tick={false} axisLine={false} domain={["dataMin - 0.2", "dataMax + 0.2"]} />
          <ZAxis range={[40, 40]} />
          <Tooltip content={<MapTip />} cursor={false} isAnimationActive={false} />
          <Legend wrapperStyle={{ fontSize: 12 }} iconType="circle" iconSize={8} />
          <Scatter name={t.mapOther} data={other} fill="var(--muted)" fillOpacity={0.35} isAnimationActive={false} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={3} fill="var(--muted)" fillOpacity={0.4} />} />
          {nb.length > 0 && (
            <Scatter name={t.mapNb} data={nb} fill={cat[1]} isAnimationActive={false} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={5} fill={cat[1]} stroke={ring} strokeWidth={2} />} />
          )}
          {me.length > 0 && (
            <Scatter name={t.mapSel} data={me} fill={cat[0]} isAnimationActive={false} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={7} fill={cat[0]} stroke={ring} strokeWidth={2} />} />
          )}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

/** 경기 지문 : 경기별 시즌 평균과의 유사도 (단일 계열) */
function Timeline({ it }: { it: PatternItem }) {
  const dark = useDarkMode();
  const t = useT().pattern;
  const c = (dark ? CATEGORICAL.dark : CATEGORICAL.light)[0];
  const data = it.tl.map(([d, n, v]) => ({ d, n, v })).sort((a, b) => a.d.localeCompare(b.d));
  return (
    <div className="h-56">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="d" {...AXIS} minTickGap={24} />
          <YAxis {...AXIS} axisLine={false} domain={[(min: number) => Math.floor(min * 10) / 10 - 0.1, 1]} tickFormatter={(v) => v.toFixed(1)} allowDecimals />
          <Tooltip
            {...TIP}
            cursor={{ stroke: "var(--axis)" }}
            formatter={(v, _k, p) => [t.tlTip((p?.payload as { n: number }).n, typeof v === "number" ? v.toFixed(3) : "-"), t.tlSim]}
          />
          <Line type="monotone" dataKey="v" name={t.tlSim} stroke={c} strokeWidth={2} dot={{ r: 3.5, strokeWidth: 0, fill: c }} activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function Tile({ label, value, sub, bar }: { label: string; value: string; sub: string; bar?: number | null }) {
  return (
    <div className="card p-4 flex flex-col gap-1.5 min-w-0">
      <p className="text-xs text-muted">{label}</p>
      <p className="num text-[24px] font-bold text-ink leading-none">{value}</p>
      {bar !== undefined && <PctlBar v={bar ?? null} className="mt-1" />}
      <p className="text-[11px] text-muted leading-relaxed">{sub}</p>
    </div>
  );
}

/** 투구 패턴 (Pitch Language Lab) : 배합 스타일 · 예측가능성 · 셋업 문법 */
export default function PatternPage() {
  const { meta, season, setSeason, pitcherId, setPitcherId, entry, error } = usePageState();
  const tt = useT();
  const t = tt.pattern;

  const [loaded, setLoaded] = useState<{ season: number; d: PatternFile | null } | null>(null);
  useEffect(() => {
    if (!season) return;
    let alive = true;
    loadPattern(season)
      .then((d) => alive && setLoaded({ season, d }))
      .catch(() => alive && setLoaded({ season, d: null }));
    return () => {
      alive = false;
    };
  }, [season]);
  const data = loaded?.season === season ? loaded.d : undefined;

  const pitchers = useMemo(() => (data ? data.items.map((it, i) => [i, it.name] as const).sort((a, b) => a[1].localeCompare(b[1])) : []), [data]);
  const sel = data && pitcherId ? data.items.findIndex((it) => it.id === pitcherId) : -1;
  const it = data && sel >= 0 ? data.items[sel] : null;

  const [query, setQuery] = useState("");
  const pick = (v: string) => {
    setQuery(v);
    const hit = pitchers.find(([, name]) => name === v);
    if (!hit || !data) return;
    setPitcherId(data.items[hit[0]].id);
    setQuery("");
  };
  const c = { season };
  const lg = data?.league;

  return (
    <main className="mx-auto w-full max-w-[1280px] px-4 pt-6 pb-10 flex flex-col gap-5">
      <header className="flex flex-wrap items-end justify-between gap-4 pt-2">
        <div className="min-w-0">
          <h1 className="text-[28px] sm:text-[32px] font-bold tracking-tight text-ink leading-tight">{t.title}</h1>
          <p className="text-sm text-ink-2 mt-2">{t.sub}</p>
        </div>
        <SeasonSelect meta={meta} season={season} onChange={setSeason} />
      </header>

      {error && <div className="card p-3 text-sm text-bad">{tt.common.loadError(error)}</div>}
      {data === null && <div className="card p-3 text-sm text-muted">{t.noData}</div>}

      {data === undefined ? (
        <LoadingBlock label={t.loading} rows={4} />
      ) : data === null ? null : (
        <>
          <section className="card p-4 sm:p-5 flex flex-col gap-2">
            <input
              type="search"
              list="pattern-pitchers"
              value={query}
              onChange={(e) => pick(e.target.value)}
              placeholder={t.pickPlaceholder}
              aria-label={t.pickPlaceholder}
              className="w-56 !py-1.5 text-sm"
            />
            <datalist id="pattern-pitchers">
              {pitchers.map(([i, name]) => (
                <option key={data.items[i].id} value={name} />
              ))}
            </datalist>
            {pitcherId && !it && entry && <p className="text-xs text-muted">{t.notIn(entry.name)}</p>}
          </section>

          {it ? (
            <>
              <section className="card p-4 sm:p-5 flex flex-wrap items-center gap-4">
                <PlayerPhoto id={it.id} name={it.name} size={56} />
                <div className="min-w-[180px] flex-1">
                  <Link href={ctxHref("/pitcher", { ...c, pitcher: it.id })} className="text-[22px] font-bold tracking-tight text-ink hover:underline underline-offset-2">
                    {it.name}
                  </Link>
                  <p className="text-sm text-ink-2 mt-1">
                    {tt.common.throws(it.hand)} · {tt.common.pitches(it.n)} · {t.games(it.g)}
                  </p>
                </div>
                <Link href={ctxHref("/similar", { ...c, pitcher: it.id })} className="chip">
                  <Icon name="search" size={14} />
                  {t.stuffLink}
                </Link>
              </section>

              <div className="grid gap-3 grid-cols-2 lg:grid-cols-4">
                <Tile label={t.tiles.flowPct} value={it.pr[2] === null ? "-" : `${Math.round(it.pr[2] * 100)}`} sub={t.tiles.flowPctSub} bar={it.pr[2] === null ? null : it.pr[2] * 100} />
                <Tile label={t.tiles.flow} value={f2(it.pr[1])} sub={t.tiles.flowSub(f2(lg?.flowMed))} />
                <Tile label={t.tiles.raw} value={f2(it.pr[0])} sub={t.tiles.rawSub} />
                <Tile label={t.tiles.types} value={String(it.pr[3])} sub={t.tiles.typesSub} />
              </div>

              <div className="grid gap-5 lg:grid-cols-2">
                <Section title={t.similar} sub={t.similarSub}>
                  <div className="overflow-x-auto -mx-5 px-5">
                    <table className="w-full text-sm tnum">
                      <thead>
                        <tr className="text-xs text-muted border-b border-line">
                          <th className="w-8 text-right py-2 pr-3">{t.simCols[0]}</th>
                          <th className="text-left py-2">{t.simCols[1]}</th>
                          <th className="text-right py-2 pr-3">{t.simCols[2]}</th>
                          <th className="text-right py-2 pr-1">{t.simCols[3]}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {it.sim.map(([j, s], r) => {
                          const o = data.items[j];
                          return (
                            <tr key={o.id} className="border-b border-grid last:border-0">
                              <td className="text-right py-2 pr-3 text-muted">{r + 1}</td>
                              <td className="py-2">
                                <span className="flex items-center gap-2.5">
                                  <PlayerPhoto id={o.id} name={o.name} size={26} />
                                  <button className="font-semibold text-ink hover:underline underline-offset-2 text-left" onClick={() => setPitcherId(o.id)}>
                                    {o.name}
                                  </button>
                                  <span className="text-muted text-xs">{o.hand}HP</span>
                                </span>
                              </td>
                              <td className="text-right py-2 pr-3 text-ink">{f3(s)}</td>
                              <td className="text-right py-2 pr-1 text-ink-2">{o.n.toLocaleString()}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </Section>
                <Section title={t.map} sub={t.mapSub}>
                  <StyleMap data={data} sel={sel} />
                </Section>
              </div>

              <Section title={t.timeline} sub={t.timelineSub}>
                <Timeline it={it} />
                <p className="text-[11px] text-muted mt-2">{t.tlNote}</p>
              </Section>

              <div className="grid gap-5 lg:grid-cols-2">
                <Section title={t.setup} sub={t.setupSub}>
                  {it.su.length === 0 ? (
                    <p className="text-sm text-muted">{t.setupNone}</p>
                  ) : (
                    <table className="w-full text-sm tnum">
                      <thead>
                        <tr className="text-xs text-muted border-b border-line">
                          <th className="text-left py-2">{t.setupCols[0]}</th>
                          <th className="text-right py-2">{t.setupCols[1]}</th>
                          <th className="text-right py-2">{t.setupCols[2]}</th>
                          <th className="text-right py-2">{t.setupCols[3]}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {it.su.map(([seq, n, share, lift]) => (
                          <tr key={seq} className="border-b border-grid last:border-0">
                            <td className="py-2 font-medium text-ink">{seq}</td>
                            <td className="text-right py-2 text-ink-2">{n}</td>
                            <td className="text-right py-2 text-ink-2">{pct(share)}</td>
                            <td className="text-right py-2 text-ink">×{lift.toFixed(2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </Section>
                <Section title={t.after} sub={t.afterSub}>
                  {it.af && lg && (
                    <>
                      <table className="w-full text-sm tnum">
                        <thead>
                          <tr className="text-xs text-muted border-b border-line">
                            <th className="text-left py-2">{t.afterCols[0]}</th>
                            <th className="text-right py-2">{t.afterCols[1]}</th>
                            <th className="text-right py-2">{t.afterCols[2]}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {[
                            [it.af[0], lg.af.repW],
                            [it.af[1], lg.af.rep],
                            [it.af[2], lg.af.zT],
                            [it.af[3], lg.af.z],
                          ].map(([v, l], r) => (
                            <tr key={r} className="border-b border-grid last:border-0">
                              <td className="py-2 text-ink-2">{t.afterRows[r]}</td>
                              <td className="text-right py-2 font-semibold text-ink">{pct(v)}</td>
                              <td className="text-right py-2 text-muted">{pct(l)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      <p className="text-[11px] text-muted mt-2">{t.afterN(it.af[4], it.af[5])}</p>
                    </>
                  )}
                </Section>
              </div>
            </>
          ) : (
            <>
              <EmptyState title={t.idle} body={t.idleBody} />
              <Section title={t.map} sub={t.mapSub}>
                <StyleMap data={data} sel={null} />
              </Section>
            </>
          )}

          {lg && (
            <Section title={t.leagueSetup} sub={t.leagueSetupSub}>
              <div className="overflow-x-auto -mx-5 px-5">
                <table className="w-full text-sm tnum">
                  <thead>
                    <tr className="text-xs text-muted border-b border-line">
                      <th className="text-left py-2">{t.leagueCols[0]}</th>
                      <th className="text-right py-2">{t.leagueCols[1]}</th>
                      <th className="text-right py-2">{t.leagueCols[2]}</th>
                      <th className="text-right py-2">{t.leagueCols[3]}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {lg.setup.map(([seq, n, wh, d]) => (
                      <tr key={seq} className="border-b border-grid last:border-0">
                        <td className="py-2 font-medium text-ink">{seq}</td>
                        <td className="text-right py-2 text-ink-2">{n.toLocaleString()}</td>
                        <td className="text-right py-2 text-ink-2">{pct(wh)}</td>
                        <td className="text-right py-2 text-ink">{`${d >= 0 ? "+" : "−"}${(Math.abs(d) * 100).toFixed(1)}%p`}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Section>
          )}
          <p className="text-[11px] text-muted leading-relaxed">{t.method(data.trainSeasons.join("·"), data.trainedAt, data.asOf)}</p>
        </>
      )}
    </main>
  );
}
