"use client";
// /research 차트 (SVG). dataviz 규칙 : 얇은 표식, 직접 라벨, 마우스를 올리면 값 표시, 표 보기 제공.
// 두 계열 색 = accent + --series-2 (dataviz 검증 통과, 밝은 화면 주황 대비 2.88 → 직접 라벨 · 표 보기로 보완)
import { useMemo, useState } from "react";
import { useChartWidth } from "@/lib/useWidth";
import { r3 as f3, sg as signed, tick } from "@/lib/researchFmt";

const f1 = (v: number) => v.toFixed(1);
const f2 = (v: number) => v.toFixed(2);
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function ticks(lo: number, hi: number, step: number) {
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v * 1000) / 1000);
  return out;
}

/** 위쪽만 둥근 막대 (기준선 쪽은 각짐). 가로 막대 : x0 = 기준선, x1 = 끝 */
function hbar(x0: number, x1: number, y: number, h: number, r = 4) {
  const dir = x1 >= x0 ? 1 : -1;
  const len = Math.abs(x1 - x0);
  const rr = Math.min(r, len, h / 2);
  if (len < 0.5) return "";
  const xe = x1;
  return dir > 0
    ? `M${x0},${y} H${xe - rr} Q${xe},${y} ${xe},${y + rr} V${y + h - rr} Q${xe},${y + h} ${xe - rr},${y + h} H${x0} Z`
    : `M${x0},${y} H${xe + rr} Q${xe},${y} ${xe},${y + rr} V${y + h - rr} Q${xe},${y + h} ${xe + rr},${y + h} H${x0} Z`;
}

// ---------------------------------------------------------------------------
// 1. 같은 점수, 다른 경로 : 두 공의 헛스윙 경로 · 타구 경로 막대
// ---------------------------------------------------------------------------
export interface PairItem {
  label: string;
  sub: string;
  w: number;
  c: number;
}

export function PairBars({ items, legend, aria }: { items: PairItem[]; legend: [string, string]; aria: string }) {
  const [box, W] = useChartWidth(720);
  // 좁은 화면 : 이름을 막대 위에 올리고 막대는 전체 폭을 쓴다
  const narrow = W < 520;
  const L = narrow ? 4 : Math.min(170, W * 0.34), R = 52, T = 6, RH = narrow ? 84 : 64, BH = 14;
  const barTop = narrow ? 38 : 0;
  const lo = Math.min(-5, ...items.flatMap((i) => [i.w, i.c])) - 1;
  const hi = Math.max(25, ...items.flatMap((i) => [i.w, i.c])) + 1;
  const x = (v: number) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  const H = T + items.length * RH + 24;
  const colors = ["var(--accent)", "var(--series-2)"];
  return (
    <div ref={box}>
      <div className="flex flex-wrap gap-4 text-[12px] text-ink-2 mb-2">
        {legend.map((l, i) => (
          <span key={l} className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-[3px]" style={{ background: colors[i] }} />
            {l}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img" aria-label={aria}>
        {ticks(lo, hi, 5).map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={T} y2={H - 20} stroke={v === 0 ? "var(--axis)" : "var(--grid)"} />
            <text x={x(v)} y={H - 6} fontSize={11} fill="var(--muted)" textAnchor="middle" className="tnum">
              {tick(v)}
            </text>
          </g>
        ))}
        {items.map((it, i) => {
          const y0 = T + i * RH + 8;
          return (
            <g key={it.label}>
              <text x={0} y={y0 + 12} fontSize={13} fill="var(--ink)" fontWeight={600}>
                {it.label}
              </text>
              <text x={0} y={y0 + 30} fontSize={12} fill="var(--muted)">
                {it.sub}
              </text>
              {[it.w, it.c].map((v, k) => {
                const y = y0 + barTop + k * (BH + 4);
                // 음수 막대의 값은 기준선 오른쪽에 둔다 (왼쪽 이름과 겹치지 않게)
                return (
                  <g key={k}>
                    <path d={hbar(x(0), x(v), y, BH)} fill={colors[k]} />
                    <text x={v >= 0 ? x(v) + 6 : x(0) + 6} y={y + BH - 2} fontSize={12} fill="var(--ink-2)" textAnchor="start" className="tnum">
                      {signed(v)}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 2. 경로 산점도 : 헛스윙 경로 (x) × 타구 경로 (y), 대각선 = 같은 총점
// ---------------------------------------------------------------------------
export interface PathPoint {
  name: string;
  pitcher: number;
  pitch_type: string;
  n: number;
  stuff: number;
  whiff_path: number;
  contact_path: number;
  "whiff%": number;
  xc: number | null;
}

export function PathScatter({
  rows,
  base,
  highlight,
  ptName,
  labels,
}: {
  rows: PathPoint[];
  base: number;
  highlight: { pitcher: number; pt: string }[];
  ptName: (pt: string) => string;
  labels: { x: string; y: string; iso: (g: number) => string; aria: string; hover: (p: PathPoint) => string; hint: string; table: string; cols: string[] };
}) {
  const [box, W] = useChartWidth(760);
  const [hov, setHov] = useState<number | null>(null);
  const H = Math.round(Math.max(300, W * 0.62));
  const L = 40, R = 16, T = 28, B = 40;
  const xs = rows.map((r) => r.whiff_path), ys = rows.map((r) => r.contact_path);
  const xlo = Math.floor(Math.min(...xs) - 1), xhi = Math.ceil(Math.max(...xs) + 1);
  const ylo = Math.floor(Math.min(...ys) - 1), yhi = Math.ceil(Math.max(...ys) + 1);
  const x = (v: number) => L + ((v - xlo) / (xhi - xlo)) * (W - L - R);
  const y = (v: number) => T + ((yhi - v) / (yhi - ylo)) * (H - T - B);
  const isHi = (r: PathPoint) => highlight.some((h) => h.pitcher === r.pitcher && h.pt === r.pitch_type);
  const hiRows = rows.map((r, i) => [r, i] as const).filter(([r]) => isHi(r));
  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * (W - L - R) + L;
    const py = ((e.clientY - rect.top) / rect.height) * (H - T - B) + T;
    let best = -1, bd = 24 * 24;
    rows.forEach((r, i) => {
      const d = (x(r.whiff_path) - px) ** 2 + (y(r.contact_path) - py) ** 2;
      if (d < bd) { bd = d; best = i; }
    });
    setHov(best >= 0 ? best : null);
  };
  // 같은 총점 대각선 : grade = base + w + c
  const isoG = [40, 50, 60, 70].filter((g) => {
    const c0 = g - base - xlo, c1 = g - base - xhi;
    return Math.max(c0, c1) > ylo && Math.min(c0, c1) < yhi;
  });
  const clipLine = (g: number) => {
    // c = g - base - w, 화면 안으로 자르기
    let w0 = xlo, w1 = xhi;
    const cAt = (w: number) => g - base - w;
    if (cAt(w0) > yhi) w0 = g - base - yhi;
    if (cAt(w1) < ylo) w1 = g - base - ylo;
    return { x1: x(w0), y1: y(cAt(w0)), x2: x(w1), y2: y(cAt(w1)) };
  };
  const sorted = useMemo(() => [...rows].sort((a, b) => b.stuff - a.stuff), [rows]);
  const hp = hov !== null ? rows[hov] : null;
  return (
    <div ref={box}>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto touch-none" role="img" aria-label={labels.aria}>
        {ticks(xlo, xhi, 5).map((v) => (
          <g key={`x${v}`}>
            <line x1={x(v)} x2={x(v)} y1={T} y2={H - B} stroke={v === 0 ? "var(--axis)" : "var(--grid)"} />
            <text x={x(v)} y={H - B + 16} fontSize={11} fill="var(--muted)" textAnchor="middle" className="tnum">
              {tick(v)}
            </text>
          </g>
        ))}
        {ticks(ylo, yhi, 2).map((v) => (
          <g key={`y${v}`}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={v === 0 ? "var(--axis)" : "var(--grid)"} />
            <text x={L - 6} y={y(v) + 4} fontSize={11} fill="var(--muted)" textAnchor="end" className="tnum">
              {tick(v)}
            </text>
          </g>
        ))}
        {isoG.map((g, gi) => {
          const l = clipLine(g);
          // 라벨은 선의 아래쪽 끝에 둔다 (강조 투구 이름은 주로 위쪽에 있다). 오른쪽 끝에 닿으면 선 왼쪽으로
          const atEdge = l.x2 > W - R - 56;
          return (
            <g key={`g${g}`}>
              <line {...l} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="6 4" />
              <text
                x={atEdge ? l.x2 - 8 : l.x2 + 4}
                y={l.y2 - 4}
                fontSize={11}
                fill="var(--muted)"
                textAnchor={atEdge ? "end" : "start"}
                stroke="var(--surface)"
                strokeWidth={3}
                paintOrder="stroke"
              >
                {/* 좁은 화면 : 첫 선만 "grade 40", 나머지는 숫자만 (라벨끼리 겹치지 않게) */}
                {W < 520 && gi > 0 ? g : labels.iso(g)}
              </text>
            </g>
          );
        })}
        {rows.map((r, i) =>
          isHi(r) ? null : <circle key={i} cx={x(r.whiff_path)} cy={y(r.contact_path)} r={3} fill="var(--ink-2)" fillOpacity={0.28} />,
        )}
        {hiRows.map(([r, i]) => {
          const cx = x(r.whiff_path), cy = y(r.contact_path);
          const right = cx < W - 150;
          return (
            <g key={`h${i}`}>
              <circle cx={cx} cy={cy} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
              <text
                x={right ? cx + 9 : cx - 9}
                y={cy - 7}
                fontSize={12}
                fill="var(--ink)"
                fontWeight={600}
                textAnchor={right ? "start" : "end"}
                stroke="var(--surface)"
                strokeWidth={3}
                paintOrder="stroke"
              >
                {r.name} · {ptName(r.pitch_type)}
              </text>
            </g>
          );
        })}
        {hp && <circle cx={x(hp.whiff_path)} cy={y(hp.contact_path)} r={6} fill="none" stroke="var(--ink)" strokeWidth={2} />}
        <text x={W - R} y={H - 4} fontSize={11} fill="var(--ink-2)" textAnchor="end">
          {labels.x} →
        </text>
        <text x={L} y={12} fontSize={11} fill="var(--ink-2)">
          ↑ {labels.y}
        </text>
        <rect x={L} y={T} width={W - L - R} height={H - T - B} fill="transparent" onPointerMove={onMove} onPointerLeave={() => setHov(null)} />
      </svg>
      <p className="text-[12px] text-muted mt-1 min-h-[18px] tnum" aria-live="polite">
        {hp ? labels.hover(hp) : labels.hint}
      </p>
      <details className="mt-2 text-[12px]">
        <summary className="cursor-pointer text-accent-ink">{labels.table}</summary>
        <div className="max-h-[320px] overflow-auto mt-2">
          <table className="w-full tnum">
            <thead className="sticky top-0 bg-surface">
              <tr className="text-muted border-b border-line">
                {labels.cols.map((c, i) => (
                  <th key={c} scope="col" className={`py-1.5 px-2 font-medium ${i === 0 ? "text-left" : "text-right"}`}>
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sorted.map((r) => (
                <tr key={`${r.pitcher}-${r.pitch_type}`} className="border-b border-line last:border-0">
                  <td className="py-1 px-2 text-ink">
                    {r.name} · {ptName(r.pitch_type)}
                  </td>
                  <td className="py-1 px-2 text-right">{f1(r.stuff)}</td>
                  <td className="py-1 px-2 text-right">{signed(r.whiff_path)}</td>
                  <td className="py-1 px-2 text-right">{signed(r.contact_path)}</td>
                  <td className="py-1 px-2 text-right">{pct(r["whiff%"])}</td>
                  <td className="py-1 px-2 text-right">{r.xc === null ? "-" : f3(r.xc)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 3. 같은 총점에서 구성 삼분위별 결과 차이 (점 + 95% 구간), 결과마다 작은 그림
// ---------------------------------------------------------------------------
export interface TercileRow {
  label: string;
  v: number;
  lo: number;
  hi: number;
}

export function TercilePanels({ panels, aria }: { panels: { title: string; unit: (v: number) => string; rows: TercileRow[] }[]; aria: string }) {
  const [box, W] = useChartWidth(760);
  const narrow = W < 560;
  const PW = narrow ? W : (W - 24) / 2;
  return (
    <div ref={box} className={`grid gap-6 ${narrow ? "" : "grid-cols-2"}`} role="group" aria-label={aria}>
      {panels.map((p) => {
        const L = 118, R = 56, T = 24, RH = 34;
        const H = T + p.rows.length * RH + 24;
        const m = Math.max(...p.rows.flatMap((r) => [Math.abs(r.lo), Math.abs(r.hi)])) * 1.15;
        const x = (v: number) => L + ((v + m) / (2 * m)) * (PW - L - R);
        return (
          <svg key={p.title} viewBox={`0 0 ${PW} ${H}`} className="w-full h-auto" role="img" aria-label={p.title}>
            <text x={0} y={14} fontSize={13} fill="var(--ink)" fontWeight={600}>
              {p.title}
            </text>
            <line x1={x(0)} x2={x(0)} y1={T} y2={H - 20} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="6 4" />
            <text x={x(0)} y={H - 6} fontSize={11} fill="var(--muted)" textAnchor="middle">
              0
            </text>
            {p.rows.map((r, i) => {
              const cy = T + i * RH + RH / 2;
              return (
                <g key={r.label}>
                  <text x={0} y={cy + 4} fontSize={12} fill="var(--ink-2)">
                    {r.label}
                  </text>
                  <line x1={x(r.lo)} x2={x(r.hi)} y1={cy} y2={cy} stroke="var(--accent)" strokeWidth={2} strokeLinecap="round" />
                  <circle cx={x(r.v)} cy={cy} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2}>
                    <title>{`${r.label}: ${p.unit(r.v)} (${p.unit(r.lo)} – ${p.unit(r.hi)})`}</title>
                  </circle>
                  <text x={PW - 2} y={cy + 4} fontSize={12} fill="var(--ink-2)" textAnchor="end" className="tnum">
                    {p.unit(r.v)}
                  </text>
                </g>
              );
            })}
          </svg>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------------------
// 4. 실측 안정화 곡선 : 표본 크기별 두 묶음 상관 (구위 = 투구 수, 헛스윙률 = 스윙 수)
// ---------------------------------------------------------------------------
export interface CurveSeries {
  label: string;
  r: number[];
  lo: number[];
  hi: number[];
  model: number[];
}

export function StabilityCurve({ ns, series, labels }: { ns: number[]; series: CurveSeries[]; labels: { x: string; y: string; ref: string; aria: string; hover: (n: number, vals: string[]) => string; hint: string; table: string; cols: string[] } }) {
  const [box, W] = useChartWidth(720);
  const [hov, setHov] = useState<number | null>(null);
  const H = 280, L = 40, R = Math.min(150, W * 0.3), T = 12, B = 40;
  const lx = (n: number) => Math.log(n);
  const x = (n: number) => L + ((lx(n) - lx(ns[0])) / (lx(ns[ns.length - 1]) - lx(ns[0]))) * (W - L - R);
  const y = (v: number) => T + (1 - Math.max(0, v)) * (H - T - B);
  const colors = ["var(--accent)", "var(--series-2)"];
  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * (W - L - R) + L;
    let best = 0;
    ns.forEach((n, i) => { if (Math.abs(x(n) - px) < Math.abs(x(ns[best]) - px)) best = i; });
    setHov(best);
  };
  const line = (vals: number[]) => vals.map((v, i) => `${i ? "L" : "M"}${x(ns[i])},${y(v)}`).join(" ");
  const band = (lo: number[], hi: number[]) => `${line(hi)} ${[...lo].map((v, i) => [v, i] as const).reverse().map(([v, i]) => `L${x(ns[i])},${y(v)}`).join(" ")} Z`;
  return (
    <div ref={box}>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto touch-none" role="img" aria-label={labels.aria}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={v === 0 ? "var(--axis)" : "var(--grid)"} />
            <text x={L - 6} y={y(v) + 4} fontSize={11} fill="var(--muted)" textAnchor="end" className="tnum">
              {v.toFixed(v === 0 || v === 1 ? 0 : 2)}
            </text>
          </g>
        ))}
        <line x1={L} x2={W - R} y1={y(0.5)} y2={y(0.5)} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="6 4" />
        <text x={W - R + 6} y={y(0.5) + 4} fontSize={11} fill="var(--muted)">
          {labels.ref}
        </text>
        {ns.map((n) => (
          <text key={n} x={x(n)} y={H - B + 16} fontSize={11} fill="var(--muted)" textAnchor="middle" className="tnum">
            {n}
          </text>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} fontSize={11} fill="var(--ink-2)" textAnchor="middle">
          {labels.x}
        </text>
        {hov !== null && <line x1={x(ns[hov])} x2={x(ns[hov])} y1={T} y2={H - B} stroke="var(--axis)" />}
        {series.map((s, k) => (
          <g key={s.label}>
            <path d={band(s.lo, s.hi)} fill={colors[k]} fillOpacity={0.12} />
            <path d={line(s.r)} fill="none" stroke={colors[k]} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
            {s.r.map((v, i) => (
              <circle key={i} cx={x(ns[i])} cy={y(v)} r={4} fill={colors[k]} stroke="var(--surface)" strokeWidth={2} />
            ))}
            <text x={x(ns[ns.length - 1]) + 10} y={y(s.r[s.r.length - 1]) + 4} fontSize={12} fill="var(--ink-2)">
              {s.label}
            </text>
          </g>
        ))}
        <rect x={L} y={T} width={W - L - R} height={H - T - B} fill="transparent" onPointerMove={onMove} onPointerLeave={() => setHov(null)} />
      </svg>
      <p className="text-[12px] text-muted mt-1 min-h-[18px] tnum" aria-live="polite">
        {hov !== null ? labels.hover(ns[hov], series.map((s) => `${f2(s.r[hov])} (${f2(s.lo[hov])}–${f2(s.hi[hov])})`)) : labels.hint}
      </p>
      <details className="mt-2 text-[12px]">
        <summary className="cursor-pointer text-accent-ink">{labels.table}</summary>
        <table className="w-full tnum mt-2">
          <thead>
            <tr className="text-muted border-b border-line">
              {labels.cols.map((c, i) => (
                <th key={c} scope="col" className={`py-1.5 px-2 font-medium ${i === 0 ? "text-left" : "text-right"}`}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ns.map((n, i) => (
              <tr key={n} className="border-b border-line last:border-0">
                <td className="py-1 px-2 text-ink">{n}</td>
                {series.flatMap((s) => [
                  <td key={`${s.label}r`} className="py-1 px-2 text-right">{`${f2(s.r[i])} (${f2(s.lo[i])}–${f2(s.hi[i])})`}</td>,
                  <td key={`${s.label}m`} className="py-1 px-2 text-right">{f2(s.model[i])}</td>,
                ])}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
