"use client";
import { Fragment, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { EmptyState, LoadingBlock, Section, pct } from "@/components/Panels";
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

/** 배합 지도 : 전체 투수(옅은 회색) · 배합이 닮은 10명 · 선택 투수 */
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

/** 경기별 배합 변화 : 경기별 시즌 평균과의 유사도 (단일 계열). 코사인 값 대신 위·아래 의미만 표시 */
function Timeline({ it }: { it: PatternItem }) {
  const dark = useDarkMode();
  const t = useT().pattern;
  const c = (dark ? CATEGORICAL.dark : CATEGORICAL.light)[0];
  const data = it.tl.map(([d, n, v]) => ({ d, n, v })).sort((a, b) => a.d.localeCompare(b.d));
  return (
    <div className="flex gap-2">
      <div className="flex flex-col justify-between text-[11px] text-muted py-2 shrink-0 w-16 text-right" aria-hidden="true">
        <span>{t.tlHigh}</span>
        <span className="pb-5">{t.tlLow}</span>
      </div>
      <div className="h-56 flex-1 min-w-0">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--grid)" />
            <XAxis dataKey="d" {...AXIS} minTickGap={24} />
            <YAxis hide domain={[(min: number) => Math.floor(min * 10) / 10 - 0.05, 1]} />
            <Tooltip {...TIP} cursor={{ stroke: "var(--axis)" }} formatter={(_v, _k, p) => [t.tlTip((p?.payload as { n: number }).n), ""]} separator="" />
            <Line type="monotone" dataKey="v" stroke={c} strokeWidth={2} dot={{ r: 3.5, strokeWidth: 0, fill: c }} activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2 }} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

/** 구종 순서 "FF→CH→CH" -> 포심 → 체인지업 → 체인지업 */
function Seq({ s }: { s: string }) {
  const pt = useT().pattern.pt;
  const parts = s.split("→");
  return (
    <span className="inline-flex flex-wrap items-center gap-x-1.5 gap-y-0.5" title={s}>
      {parts.map((p, i) => (
        <Fragment key={i}>
          {i > 0 && <Icon name="arrowRight" size={12} className="text-muted" />}
          <span>{pt[p] ?? p}</span>
        </Fragment>
      ))}
    </span>
  );
}

/** 다음 공 예측도 : 보정 지수 백분위 하나만 (0 = 덜 읽힘, 1 = 잘 읽힘) */
function Readability({ p }: { p: number | null }) {
  const t = useT().pattern.read;
  if (p === null) return null;
  const level = t.levels[Math.min(4, Math.floor(p * 5))];
  const v = Math.round(p * 100);
  return (
    <div className="flex flex-col gap-2 min-w-0">
      <p className="text-xs text-muted">{t.title}</p>
      <p className="text-[20px] font-bold text-ink leading-none">{level}</p>
      <div className="relative h-1.5 rounded-full bg-surface-3 mt-1" role="img" aria-label={`${level}, ${t.pctl(v)}`}>
        <span className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full bg-accent ring-2 ring-[var(--surface)]" style={{ left: `${Math.min(97, Math.max(3, v))}%` }} />
      </div>
      <div className="flex justify-between text-[11px] text-muted">
        <span>{t.low}</span>
        <span className="num">{t.pctl(v)}</span>
        <span>{t.high}</span>
      </div>
      <p className="text-xs text-ink-2 leading-relaxed">{t.sub}</p>
      <p className="text-xs text-muted leading-relaxed">{t.note}</p>
    </div>
  );
}

/** 볼배합 (Pitch Language Lab) : 배합이 닮은 투수 · 경기별 배합 변화 · 자주 쓰는 공 순서 */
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
  const topSim = it?.sim[0]?.[1] ?? 1;

  return (
    <main className="mx-auto w-full max-w-[1280px] px-4 pt-6 pb-10 flex flex-col gap-5">
      <header className="flex flex-wrap items-end justify-between gap-4 pt-2">
        <div className="min-w-0 max-w-[62ch]">
          <h1 className="text-[28px] sm:text-[32px] font-bold tracking-tight text-ink leading-tight">{t.title}</h1>
          <p className="text-sm text-ink-2 mt-2 leading-relaxed">{t.sub}</p>
        </div>
        <SeasonSelect meta={meta} season={season} onChange={setSeason} />
      </header>

      {error && <div className="card p-3 text-sm text-bad">{tt.common.loadError(error)}</div>}
      {data === null && <div className="card p-3 text-sm text-muted">{t.noData}</div>}

      {data === undefined ? (
        <LoadingBlock label={t.loading} rows={4} />
      ) : data === null ? null : (
        <>
          <div className="flex flex-col gap-2">
            <label className="relative w-full sm:w-72">
              <span className="sr-only">{t.pickPlaceholder}</span>
              <Icon name="search" size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted pointer-events-none" />
              <input type="search" list="pattern-pitchers" value={query} onChange={(e) => pick(e.target.value)} placeholder={t.pickPlaceholder} className="w-full !pl-9 !py-2 text-sm" />
            </label>
            <datalist id="pattern-pitchers">
              {pitchers.map(([i, name]) => (
                <option key={data.items[i].id} value={name} />
              ))}
            </datalist>
            {pitcherId && !it && entry && <p className="text-xs text-muted">{t.notIn(entry.name)}</p>}
          </div>

          {it ? (
            <>
              <section className="card p-5 sm:p-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,360px)] lg:items-center">
                <div className="flex flex-wrap items-center gap-4 min-w-0">
                  <PlayerPhoto id={it.id} name={it.name} size={64} />
                  <div className="min-w-[180px] flex-1">
                    <Link href={ctxHref("/pitcher", { ...c, pitcher: it.id })} className="text-[24px] font-bold tracking-tight text-ink hover:underline underline-offset-4">
                      {it.name}
                    </Link>
                    <p className="text-sm text-ink-2 mt-1">
                      {tt.common.throws(it.hand)} · {tt.common.pitches(it.n)} · {t.games(it.g)} · {t.types(it.pr[3])}
                    </p>
                    <Link href={ctxHref("/similar", { ...c, pitcher: it.id })} className="inline-flex items-center gap-1 text-xs text-accent hover:underline underline-offset-2 mt-2">
                      {t.stuffLink}
                      <Icon name="arrowRight" size={12} />
                    </Link>
                  </div>
                </div>
                <div className="lg:border-l lg:border-line lg:pl-6 border-t border-line pt-5 lg:border-t-0 lg:pt-0">
                  <Readability p={it.pr[2]} />
                </div>
              </section>

              <div className="grid gap-5 lg:grid-cols-2">
                <Section title={t.similar} sub={t.similarSub}>
                  <div className="overflow-x-auto -mx-5 px-5">
                    <table className="w-full text-sm tnum">
                      <thead>
                        <tr className="text-xs text-muted border-b border-line">
                          <th className="w-8 text-right py-2 pr-3 font-normal">{t.simCols[0]}</th>
                          <th className="text-left py-2 font-normal">{t.simCols[1]}</th>
                          <th className="text-left py-2 px-3 font-normal w-[28%]">{t.simCols[2]}</th>
                          <th className="text-right py-2 pr-1 font-normal">{t.simCols[3]}</th>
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
                                  <span className="text-muted text-xs">{tt.common.throws(o.hand)}</span>
                                </span>
                              </td>
                              <td className="py-2 px-3" title={s.toFixed(3)}>
                                <span className="block h-1.5 rounded-full bg-surface-3">
                                  <span className="block h-full rounded-full bg-accent" style={{ width: `${Math.max(6, (s / topSim) * 100)}%`, opacity: 0.55 + 0.45 * (s / topSim) }} />
                                </span>
                              </td>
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
                <p className="text-[11px] text-muted mt-3">{t.tlNote}</p>
              </Section>

              <div className="grid gap-5 lg:grid-cols-2">
                <Section title={t.setup} sub={t.setupSub}>
                  {it.su.length === 0 ? (
                    <p className="text-sm text-muted">{t.setupNone}</p>
                  ) : (
                    <table className="w-full text-sm tnum">
                      <thead>
                        <tr className="text-xs text-muted border-b border-line">
                          <th className="text-left py-2 font-normal">{t.setupCols[0]}</th>
                          <th className="text-right py-2 font-normal">{t.setupCols[1]}</th>
                          <th className="text-right py-2 font-normal">{t.setupCols[2]}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {it.su.map(([seq, n, , lift]) => (
                          <tr key={seq} className="border-b border-grid last:border-0">
                            <td className="py-2.5 font-medium text-ink">
                              <Seq s={seq} />
                            </td>
                            <td className="text-right py-2.5 text-ink-2">{n}</td>
                            <td className="text-right py-2.5 font-semibold text-ink">{t.times(lift)}</td>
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
                            <th className="text-left py-2 font-normal">{t.afterCols[0]}</th>
                            <th className="text-right py-2 font-normal">{t.afterCols[1]}</th>
                            <th className="text-right py-2 font-normal">{t.afterCols[2]}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {[
                            [it.af[0], lg.af.repW],
                            [it.af[1], lg.af.rep],
                            [it.af[2], lg.af.zT],
                            [it.af[3], lg.af.z],
                          ].map(([v, l], r) => (
                            <tr key={r} className={r % 2 === 1 ? "border-b border-line last:border-0" : ""}>
                              <td className={`py-2 ${r % 2 === 0 ? "text-ink" : "text-muted text-xs"}`}>{t.afterRows[r]}</td>
                              <td className={`text-right py-2 ${r % 2 === 0 ? "font-semibold text-ink" : "text-muted text-xs"}`}>{pct(v)}</td>
                              <td className={`text-right py-2 text-muted ${r % 2 === 0 ? "" : "text-xs"}`}>{pct(l)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      <p className="text-[11px] text-muted mt-3">{t.afterN(it.af[4], it.af[5])}</p>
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
                <table className="w-full min-w-[460px] text-sm tnum">
                  <thead>
                    <tr className="text-xs text-muted border-b border-line">
                      <th className="text-left py-2 font-normal">{t.leagueCols[0]}</th>
                      <th className="text-right pl-4 py-2 font-normal">{t.leagueCols[1]}</th>
                      <th className="text-right pl-4 py-2 font-normal">{t.leagueCols[2]}</th>
                      <th className="text-right pl-4 py-2 font-normal">{t.leagueCols[3]}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {lg.setup.map(([seq, n, wh, d]) => (
                      <tr key={seq} className="border-b border-grid last:border-0">
                        <td className="py-2.5 font-medium text-ink">
                          <Seq s={seq} />
                        </td>
                        <td className="text-right pl-4 py-2.5 text-ink-2">{n.toLocaleString()}</td>
                        <td className="text-right pl-4 py-2.5 text-ink-2">{pct(wh)}</td>
                        <td className="text-right pl-4 py-2.5 font-semibold text-ink">{`${d >= 0 ? "+" : "−"}${(Math.abs(d) * 100).toFixed(1)}%p`}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Section>
          )}

          <details className="card px-5 sm:px-6 py-4 text-[13px] text-ink-2 leading-relaxed">
            <summary className="cursor-pointer font-semibold text-ink text-[15px] flex items-center gap-2">
              <Icon name="chevronRight" size={16} className="chev text-muted" />
              {t.method.summary}
            </summary>
            <ul className="list-disc pl-5 mt-2 flex flex-col gap-1.5 max-w-[80ch]">
              <li>{t.method.words}</li>
              <li>{t.method.similar}</li>
              <li>{t.method.timeline}</li>
              {it && <li>{t.method.read(f2(it.pr[0]), f2(lg?.rawMed), f2(it.pr[1]), f2(lg?.flowMed))}</li>}
            </ul>
            <p className="mt-2 text-muted">{t.method.data(data.trainSeasons.join("·"), data.trainedAt, data.asOf)}</p>
          </details>
        </>
      )}
    </main>
  );
}
