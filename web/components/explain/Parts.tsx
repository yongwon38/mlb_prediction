"use client";
import Waterfall from "@/components/explain/Waterfall";
import { ChinCaveatItems, NativePitchDetail } from "@/components/explain/Native";
import { pitchColor } from "@/lib/colors";
import { EXPLAIN_FEAT_KEYS, FEAT_INFO, GROUP_FEATS, fmtSigned, groupDetail, topReasons } from "@/lib/explain";
import type { ExplainMethod, ExplainPitch, LeagueExplain } from "@/lib/types";
import { groupNames, useT } from "@/lib/i18n";
import Icon from "@/components/Icon";

export function PtLabel({ pt, pitchTypes, dark, name }: { pt: string; pitchTypes: string[]; dark: boolean; name?: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="w-2.5 h-2.5 rounded-full" style={{ background: pitchColor(pitchTypes, pt, dark) }} />
      <span className="font-medium">{pt}</span>
      {name && <span className="text-muted hidden sm:inline">{name}</span>}
    </span>
  );
}

export function ReasonList({ reasons }: { reasons: ReturnType<typeof topReasons> | null }) {
  const t = useT();
  if (!reasons || (!reasons.up.length && !reasons.down.length)) return <p className="text-sm text-muted">{t.explain.noneStandout}</p>;
  const item = (r: (typeof reasons.up)[number], up: boolean) => (
    <li key={r.name} className="flex gap-2">
      <span className={`shrink-0 h-fit inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded-full ${up ? "text-good bg-good/10" : "text-bad bg-bad/10"}`}>
        <Icon name={up ? "trendUp" : "trendDown"} size={12} strokeWidth={2} />
        {up ? t.explain.up : t.explain.down}
      </span>
      <span>
        <b className="text-ink">
          {r.name} {t.common.points(fmtSigned(r.value, 1))}
        </b>
        {r.detail && <span className="text-ink-2">: {r.detail}</span>}
      </span>
    </li>
  );
  return (
    <ul className="flex flex-col gap-2 text-sm">
      {reasons.up.map((r) => item(r, true))}
      {reasons.down.map((r) => item(r, false))}
    </ul>
  );
}

export function PitchDetail({ p, lg }: { p: ExplainPitch; lg: LeagueExplain }) {
  const t = useT();
  const ref = lg.pitchTypes[p.pt]?.feat;
  const groups = groupNames(t, lg.groups);
  const head = t.explain.rawHead;
  return (
    <div className="flex flex-col gap-3">
      <Waterfall groups={groups} c={p.c!} base={lg.base} final={p.s as number} />
      <table className="w-full text-xs tnum">
        <thead>
          <tr className="text-muted border-b border-grid">
            <th className="text-left font-normal py-1.5">{head[0]}</th>
            <th className="text-right font-normal py-1.5">{head[1]}</th>
            <th className="text-right font-normal py-1.5">{t.explain.lgAvg(p.pt)}</th>
            <th className="text-right font-normal py-1.5">{head[3]}</th>
            <th className="text-right font-normal py-1.5 pl-2">{head[4]}</th>
          </tr>
        </thead>
        <tbody>
          {EXPLAIN_FEAT_KEYS.map((k) => {
            const info = FEAT_INFO[k];
            const v = p.f[k];
            const r = ref?.[k];
            const g = GROUP_FEATS.findIndex((fs) => fs.includes(k));
            if (v == null && r == null) return null; // 이 모델 버전에 없는 값 (예 : 보정 HAA)
            return (
              <tr key={k} className="border-b border-grid last:border-0">
                <td className="py-1.5 text-ink-2">{t.feat[k]}</td>
                <td className="py-1.5 text-right text-ink font-medium">{v == null ? "-" : `${v.toFixed(info.nd)}${info.unit}`}</td>
                <td className="py-1.5 text-right text-ink-2">{r == null ? "-" : r.toFixed(info.nd)}</td>
                <td className="py-1.5 text-right text-ink-2">{v == null || r == null ? "-" : fmtSigned(v - r, info.nd)}</td>
                <td className="py-1.5 text-right pl-2 text-ink-2">{g >= 0 ? `${groups[g]} ${fmtSigned(p.c![g], 1)}` : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="text-xs text-muted">
        {groupDetail([p], lg.groups.length - 1, lg, t)}: {t.common.points(fmtSigned(p.c![lg.groups.length - 1], 1))}
      </p>
      {lg.native && <NativePitchDetail p={p} lg={lg} />}
    </div>
  );
}

/** 변수별 해석 가이드 : 요인 그룹 순서대로 변수 정의와 읽는 법 (기본 접힘) */
export function VariableGuide({ lg }: { lg: LeagueExplain }) {
  const t = useT();
  const g = t.explain.guide;
  const names = groupNames(t, lg.groups);
  return (
    <details className="card p-4 text-xs text-ink-2 leading-relaxed">
      <summary className="cursor-pointer font-semibold text-ink text-sm flex items-center gap-2"><Icon name="chevronRight" size={14} className="chev text-muted" />{g.summary}</summary>
      <ul className="list-disc pl-5 mt-2 flex flex-col gap-1">
        {g.intro.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ul>
      <div className="mt-3 grid gap-4 lg:grid-cols-2">
        {g.groups.slice(0, names.length).map((grp, i) => (
          <section key={names[i]} className="flex flex-col gap-2">
            <h3 className="text-sm font-semibold text-ink border-b border-grid pb-1">{names[i]}</h3>
            {grp.vars.map((v) => (
              <div key={v.name}>
                <p className="font-medium text-ink">{v.name}</p>
                <p className="text-muted">{v.def}</p>
                <ul className="list-disc pl-5 mt-1 flex flex-col gap-0.5">
                  {v.read.map((s) => (
                    <li key={s}>{s}</li>
                  ))}
                </ul>
              </div>
            ))}
          </section>
        ))}
      </div>
    </details>
  );
}

export function Caveats({ method }: { method: ExplainMethod }) {
  const c = useT().explain.caveats;
  const hof = method.startsWith("shapley"); // HOF-Net-R : 요인 그룹 Shapley
  const chin = method === "lfc"; // CHIN : 모델 고유 분해
  const name = { shap: c.shap, saabas: c.saabas, shapley: c.shapley, "shapley-sampled": c.shapleySampled, "shapley-mixed": c.shapleyMixed, lfc: c.lfc }[method];
  return (
    <details className="card p-4 text-xs text-ink-2 leading-relaxed" open>
      <summary className="cursor-pointer font-semibold text-ink text-sm flex items-center gap-2"><Icon name="chevronRight" size={14} className="chev text-muted" />{c.summary}</summary>
      <ul className="list-disc pl-5 mt-2 flex flex-col gap-1">
        <li>
          {chin ? c.c1aChin : hof ? c.c1aHof : c.c1a}
          <b>{name}</b>.{method === "saabas" && c.saabasNote}
          {hof && c.shapleyNote}
          {chin && c.lfcNote}
          {c.c1b}
          <b>{c.c1c}</b>
          {chin ? c.c1dChin : hof ? c.c1dHof : c.c1d}
        </li>
        {chin && <ChinCaveatItems />}
        <li>{c.c2}</li>
        <li>{c.c3}</li>
        <li>{c.c4}</li>
        <li>{c.c5}</li>
        <li>{c.c6}</li>
      </ul>
    </details>
  );
}
