"use client";
import Link from "next/link";
import { useT } from "@/lib/i18n";
import { RESEARCH as R, type LeaderRow } from "@/lib/research";
import Icon from "@/components/Icon";

const f3 = (v: number) => v.toFixed(3);
const f1 = (v: number) => v.toFixed(1);
const signed = (v: number, d = 1) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`;
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function H2({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <h2 id={id} className="scroll-mt-28 text-[22px] sm:text-[26px] font-bold tracking-[-0.02em] text-ink mt-12 mb-3">
      {children}
    </h2>
  );
}

function P({ children }: { children: React.ReactNode }) {
  return <p className="text-[16px] leading-[1.75] text-ink-2 mt-3">{children}</p>;
}

/** 표 : 첫 열 왼쪽, 나머지 숫자 오른쪽 */
function Table({ head, rows, caption, hi }: { head: string[]; rows: (string | number)[][]; caption: string; hi?: number }) {
  return (
    <figure className="mt-5 card overflow-x-auto">
      <table className="w-full text-[14px] tnum">
        <thead>
          <tr className="border-b border-line text-muted text-[12px]">
            {head.map((h, i) => (
              <th key={i} scope="col" className={`px-4 py-2.5 font-medium ${i === 0 ? "text-left" : "text-right"}`}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, j) => (
            <tr key={j} className={`border-b border-line last:border-0 ${hi === j ? "bg-accent-soft" : ""}`}>
              {r.map((c, i) => (
                <td key={i} className={`px-4 py-2.5 ${i === 0 ? "text-left text-ink font-medium whitespace-nowrap" : "text-right text-ink-2"}`}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption className="px-4 py-2.5 text-[12px] text-muted border-t border-line leading-relaxed">{caption}</figcaption>
    </figure>
  );
}

/** 두 경로 리더보드 */
function Leaders({ rows, title, sub, focus }: { rows: LeaderRow[]; title: string; sub: string; focus: "w" | "c" }) {
  const t = useT();
  const T = t.research;
  return (
    <figure className="card overflow-hidden">
      <div className="px-4 pt-4 pb-2">
        <h3 className="text-[15px] font-semibold text-ink">{title}</h3>
        <p className="text-[12px] text-muted mt-0.5">{sub}</p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-[13px] tnum">
          <thead>
            <tr className="border-y border-line text-muted text-[11px]">
              <th scope="col" className="text-left font-medium px-4 py-2">{T.leaderCols[0]}</th>
              <th scope="col" className="text-right font-medium px-2 py-2">{T.leaderCols[1]}</th>
              <th scope="col" className={`text-right font-medium px-2 py-2 ${focus === "w" ? "text-ink" : ""}`}>{T.leaderCols[2]}</th>
              <th scope="col" className={`text-right font-medium px-2 py-2 ${focus === "c" ? "text-ink" : ""}`}>{T.leaderCols[3]}</th>
              <th scope="col" className="text-right font-medium px-4 py-2">{focus === "w" ? T.leaderCols[4] : T.leaderCols[5]}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.id}-${r.pt}`} className="border-b border-line last:border-0">
                <td className="px-4 py-2">
                  <Link href={`/pitcher?season=2026&pitcher=${r.id}`} className="text-ink font-medium hover:text-accent transition-colors">
                    {r.name}
                  </Link>
                  <span className="text-muted"> · {t.pattern.pt[r.pt as keyof typeof t.pattern.pt] ?? r.pt}</span>
                </td>
                <td className="text-right px-2 py-2 text-ink-2">{f1(r.stuff)}</td>
                <td className={`text-right px-2 py-2 ${focus === "w" ? "text-ink font-semibold" : "text-ink-2"}`}>{signed(r.w)}</td>
                <td className={`text-right px-2 py-2 ${focus === "c" ? "text-ink font-semibold" : "text-ink-2"}`}>{signed(r.c)}</td>
                <td className="text-right px-4 py-2 text-ink-2">{focus === "w" ? pct(r.whiff) : r.xwobacon.toFixed(3).replace(/^0/, "")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}

/** /research : SABR 출품용 대표 글 (방법 · 검증 · 2026 결과 · 한계 · 재현) */
export default function ResearchArticle() {
  const t = useT();
  const T = t.research;
  const M = T.models;
  const v = R.validity2026;
  const s = R.stability;
  const p = R.predictive;
  // CHIN 그룹 순서 = EXPLAIN_GROUPS, 마지막 그룹은 투구손만 (구종 이름은 입력이 아님)
  const gName = (i: number) => (i === t.groups.length - 1 ? t.handOnly : t.groups[i]);
  return (
    <main className="mx-auto w-full max-w-[1280px] px-4 pb-16">
      <article className="mx-auto max-w-[760px]">
        <header className="pt-10 sm:pt-14 pb-6 border-b border-line">
          <p className="eyebrow mb-3 text-accent">{T.eyebrow}</p>
          <h1 className="text-[30px] sm:text-[42px] font-bold tracking-[-0.03em] text-ink leading-[1.15]">{T.title}</h1>
          <p className="text-[18px] text-ink-2 mt-4 leading-relaxed">{T.dek}</p>
          <p className="text-[13px] text-muted mt-5">
            <span className="text-ink font-semibold">{T.author}</span> · {T.published(R.published)} · {T.launched(R.launched)}
          </p>
        </header>

        <section aria-label={T.keyTitle} className="mt-8 card p-5 sm:p-6 bg-accent-soft border-0">
          <h2 className="text-[15px] font-semibold text-ink flex items-center gap-2">
            <Icon name="layers" size={16} className="text-accent" />
            {T.keyTitle}
          </h2>
          <ul className="mt-3 flex flex-col gap-2.5 text-[15px] leading-relaxed text-ink-2 list-disc pl-5">
            {T.key(R).map((k, i) => (
              <li key={i}>{k}</li>
            ))}
          </ul>
        </section>

        <H2 id="question">{T.qTitle}</H2>
        {T.q.map((x, i) => (
          <P key={i}>{x}</P>
        ))}

        <H2 id="data">{T.dataTitle}</H2>
        <P>{T.data(R.pitches)}</P>

        <H2 id="method">{T.methodTitle}</H2>
        <ol className="mt-4 flex flex-col gap-3">
          {T.steps.map((x, i) => (
            <li key={i} className="card px-4 py-3.5 flex gap-3.5">
              <span className="w-7 h-7 rounded-full bg-accent-soft text-accent flex items-center justify-center shrink-0 text-[13px] font-bold tnum">{i + 1}</span>
              <span className="text-[15px] leading-relaxed text-ink-2">
                <b className="text-ink">{x[0]}</b> {x[1]}
              </span>
            </li>
          ))}
        </ol>
        <h3 className="text-[17px] font-semibold text-ink mt-8">{T.chinTitle}</h3>
        {T.chin.map((x, i) => (
          <P key={i}>{x}</P>
        ))}
        <figure className="mt-5 card px-5 py-4 text-center">
          <p className="text-[15px] sm:text-[17px] text-ink font-medium tnum">{T.formula}</p>
          <figcaption className="text-[12px] text-muted mt-2">{T.formulaNote}</figcaption>
        </figure>

        <H2 id="validation">{T.valTitle}</H2>
        <P>{T.valIntro}</P>
        <Table
          head={T.valHead}
          rows={(["chin", "lgbm", "hof"] as const).map((k) => [M[k], f3(v[k].whiff), f3(v[k].xwobacon)])}
          hi={0}
          caption={T.valCaption(R.validityGroups2026, R.delta.lgbm, R.delta.hof)}
        />
        <P>{T.stabIntro}</P>
        <Table
          head={T.stabHead}
          rows={[
            ...(["chin", "lgbm", "hof"] as const).map((k) => [M[k], f3(s.y2425[k]), f3(s.y2526[k]), f3(p.y2425[k]), f3(p.y2526[k])]),
            [T.whiffItself, f3(s.y2425.whiff), f3(s.y2526.whiff), f3(p.y2425.whiff), f3(p.y2526.whiff)],
          ]}
          hi={0}
          caption={T.stabCaption(R.stabilityGroups)}
        />
        <P>{T.splitHalf(R.splitHalf)}</P>

        <H2 id="findings">{T.findTitle}</H2>
        <P>{T.findIntro(R.pathValidity)}</P>
        <div className="mt-5 grid gap-4">
          <Leaders rows={R.leadersWhiff} title={T.whiffLeaders} sub={T.leadersSub} focus="w" />
          <Leaders rows={R.leadersContact} title={T.contactLeaders} sub={T.leadersSub} focus="c" />
        </div>
        <P>{T.findRead}</P>
        <h3 className="text-[17px] font-semibold text-ink mt-8">{T.interTitle}</h3>
        <P>{T.interIntro}</P>
        <Table
          head={T.interHead}
          rows={R.interactions.map((x) => [x.set.length === 1 ? T.within(gName(x.set[0])) : x.set.map(gName).join(" × "), f3(x.abs)])}
          caption={T.interCaption}
        />

        <H2 id="limits">{T.limitTitle}</H2>
        <ul className="mt-3 flex flex-col gap-2.5 text-[16px] leading-[1.75] text-ink-2 list-disc pl-5">
          {T.limits(R).map((x, i) => (
            <li key={i}>{x}</li>
          ))}
        </ul>

        <H2 id="reproduce">{T.reproTitle}</H2>
        <P>{T.repro}</P>
        <ul className="mt-4 flex flex-col gap-2 text-[15px]">
          {T.links.map(([label, href]) => (
            <li key={href}>
              <a href={href} className="text-accent-ink hover:underline inline-flex items-center gap-1.5" {...(href.startsWith("http") ? { target: "_blank", rel: "noopener noreferrer" } : {})}>
                <Icon name="chevronRight" size={14} />
                {label}
              </a>
            </li>
          ))}
        </ul>
        <div className="mt-10 card px-5 py-4">
          <p className="text-[12px] text-muted font-medium">{T.citeTitle}</p>
          <p className="text-[13px] text-ink-2 mt-1.5 leading-relaxed break-words">{T.cite(R.published)}</p>
        </div>
      </article>
    </main>
  );
}
