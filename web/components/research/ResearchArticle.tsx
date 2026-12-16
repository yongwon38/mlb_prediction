"use client";
import Link from "next/link";
import { useT } from "@/lib/i18n";
import { RESEARCH as R, type LeaderRow, type CI } from "@/lib/research";
import { r2, r3, sg, p1 } from "@/lib/researchFmt";
import Icon from "@/components/Icon";
import { PairBars, PathScatter, TercilePanels, StabilityCurve } from "./ResearchCharts";

const f1 = (v: number) => v.toFixed(1);
const pc = (v: number) => `${p1(v)}%`;
// 구간 안에서는 줄을 바꾸지 않는다 (NBSP + word joiner). 값과 구간 사이에서만 줄바꿈된다
const ciCell = (c: CI, f: (v: number) => string = r2) => `${f(c[0])} (${f(c[1])} –⁠ ${f(c[2])})`;

/** 본문 표기 : [문구](https://…) -> 링크, D_W · D_C -> 아래 첨자, π̂ · μ̂ -> 세리프 (결합 기호가 어긋나지 않게) */
function Rich({ text }: { text: string | number }) {
  if (typeof text === "number") return <>{text}</>;
  const out: React.ReactNode[] = [];
  const re = /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)|D_([WC])|([πμ]̂)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    if (m[1])
      out.push(
        <a key={m.index} href={m[2]} target="_blank" rel="noopener noreferrer" className="text-accent-ink hover:underline">
          {m[1]}
        </a>,
      );
    else if (m[3])
      out.push(
        <span key={m.index}>
          D<sub className="text-[0.75em]">{m[3]}</sub>
        </span>,
      );
    else
      out.push(
        // 모자는 ::after 로 그린다 (복사하면 π · μ 만 남음)
        <span
          key={m.index}
          className="relative inline-block leading-none after:content-['ˆ'] after:absolute after:inset-x-0 after:top-0 after:text-center after:leading-none"
        >
          {m[4][0]}
        </span>,
      );
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return <>{out}</>;
}

function H2({ id, num, children }: { id: string; num: number; children: React.ReactNode }) {
  return (
    <h2 id={id} className="scroll-mt-28 text-[22px] sm:text-[26px] font-bold tracking-[-0.02em] text-ink mt-14 mb-3">
      <span className="text-muted tnum mr-1.5">{num}</span>{" "}
      {children}
    </h2>
  );
}

function H3({ children }: { children: React.ReactNode }) {
  return <h3 className="text-[17px] font-semibold text-ink mt-9">{children}</h3>;
}

function P({ children }: { children: React.ReactNode }) {
  return (
    <p className="text-[16px] leading-[1.75] text-ink-2 mt-3">
      {typeof children === "string" ? <Rich text={children} /> : children}
    </p>
  );
}

/** 표 : 첫 열 왼쪽, 나머지는 align (기본 숫자 오른쪽). sep = 위에 굵은 구분선을 둘 행 번호 */
function Table({
  head,
  rows,
  caption,
  hi,
  align,
  sep,
  wrapFirst,
  dense,
}: {
  head: string[];
  rows: (string | number)[][];
  caption: string;
  hi?: number[];
  align?: ("l" | "r")[];
  sep?: number[];
  wrapFirst?: boolean;
  /** 열이 많은 표 : 작은 글씨, 좁은 여백, 값 줄바꿈 없음 */
  dense?: boolean;
}) {
  const al = (i: number) => (i === 0 ? "text-left" : (align?.[i] ?? "r") === "l" ? "text-left" : "text-right");
  const pad = dense ? "px-2 first:pl-4 last:pr-4 py-2" : "px-3 sm:px-4 py-2.5";
  return (
    <figure className="mt-5 card overflow-hidden">
      <div className="overflow-x-auto">
        <table className={`w-full tnum ${dense ? "text-[13px]" : "text-[14px]"}`}>
          <thead>
            <tr className="border-b border-line text-muted text-[12px]">
              {head.map((h, i) => (
                <th key={i} scope="col" className={`${pad} font-medium align-bottom ${al(i)}`}>
                  <Rich text={h} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, j) => (
              <tr
                key={j}
                className={`${sep?.includes(j) ? "border-t-2 border-t-line-strong" : ""} border-b border-line last:border-b-0 ${hi?.includes(j) ? "bg-accent-soft" : ""}`}
              >
                {r.map((c, i) => (
                  <td
                    key={i}
                    className={`${pad} align-top ${al(i)} ${i === 0 ? `text-ink font-medium ${wrapFirst ? "" : "whitespace-nowrap"}` : `text-ink-2 ${dense ? "whitespace-nowrap" : ""}`}`}
                  >
                    <Rich text={c} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="px-4 py-2.5 text-[12px] text-muted border-t border-line leading-relaxed">
        <Rich text={caption} />
      </figcaption>
    </figure>
  );
}

/** 차트 틀 : 카드 + 캡션 */
function Figure({ caption, children }: { caption: string; children: React.ReactNode }) {
  return (
    <figure className="mt-5 card p-4 sm:p-5">
      {children}
      <figcaption className="mt-3 pt-3 text-[12px] text-muted border-t border-line leading-relaxed">
        <Rich text={caption} />
      </figcaption>
    </figure>
  );
}

/** 두 경로 리더보드 */
function Leaders({ rows, title, sub, focus }: { rows: LeaderRow[]; title: string; sub: string; focus: "w" | "c" }) {
  const t = useT();
  const T = t.research;
  const C = T.leaderCols;
  const pt = (x: string) => t.pattern.pt[x as keyof typeof t.pattern.pt] ?? x;
  return (
    <figure className="card overflow-hidden">
      <div className="px-4 pt-4 pb-2">
        <h4 className="text-[15px] font-semibold text-ink">{title}</h4>
        <p className="text-[12px] text-muted mt-0.5">{sub}</p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-[13px] tnum">
          <thead>
            <tr className="border-y border-line text-muted text-[11px]">
              <th scope="col" className="text-left font-medium px-4 py-2">{C[0]}</th>
              <th scope="col" className="text-right font-medium px-2 py-2">{C[1]}</th>
              <th scope="col" className={`text-right font-medium px-2 py-2 ${focus === "w" ? "text-ink" : ""}`}>{C[2]}</th>
              <th scope="col" className={`text-right font-medium px-2 py-2 ${focus === "c" ? "text-ink" : ""}`}>{C[3]}</th>
              <th scope="col" className="text-right font-medium px-2 py-2">{C[4]}</th>
              <th scope="col" className="text-right font-medium px-2 py-2">{C[5]}</th>
              <th scope="col" className="text-right font-medium px-4 py-2">{C[6]}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.id}-${r.pt}`} className="border-b border-line last:border-0">
                <td className="px-4 py-2 whitespace-nowrap">
                  <Link href={`/pitcher?season=2026&pitcher=${r.id}`} className="text-ink font-medium hover:text-accent transition-colors">
                    {r.name}
                  </Link>
                  <span className="text-muted"> · {pt(r.pt)}</span>
                </td>
                <td className="text-right px-2 py-2 text-ink-2">{f1(r.stuff)}</td>
                <td className={`text-right px-2 py-2 ${focus === "w" ? "text-ink font-semibold" : "text-ink-2"}`}>{sg(r.w)}</td>
                <td className={`text-right px-2 py-2 ${focus === "c" ? "text-ink font-semibold" : "text-ink-2"}`}>{sg(r.c)}</td>
                <td className="text-right px-2 py-2 text-ink-2">{pc(r.whiff)}</td>
                <td className="text-right px-2 py-2 text-ink-2">{r3(r.xwobacon)}</td>
                <td className="text-right px-4 py-2 text-muted">{r.bip}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}

const SECTIONS = ["same-grade", "question", "data", "method", "validation", "findings", "physics", "sinkers", "counter", "conclusion", "limits", "reproduce"] as const;

/** /research : SABR 출품용 연구 글 v2 */
export default function ResearchArticle() {
  const t = useT();
  const T = t.research;
  const M = T.models;
  const ptName = (x: string) => t.pattern.pt[x as keyof typeof t.pattern.pt] ?? x;
  // FanGraphs 구종 : FA = 포심, SL = 슬라이더 + 스위퍼
  const fgPt = (x: string) => (x === "SL" ? T.fgSlider : ptName(x === "FA" ? "FF" : x));
  // CHIN 그룹 순서 = EXPLAIN_GROUPS, 마지막 그룹은 투구손만 (구종 이름은 입력이 아님)
  const gName = (i: number) => (i === t.groups.length - 1 ? t.handOnly : t.groups[i]);
  const titles = [T.s1Title, T.s2Title, T.s3Title, T.s4Title, T.s5Title, T.s6Title, T.s7Title, T.s8Title, T.s9Title, T.conclTitle, T.limitTitle, T.reproTitle];
  const num = (id: (typeof SECTIONS)[number]) => SECTIONS.indexOf(id) + 1;
  const { meyer: m, bassitt: b } = R.cases;
  const v = R.validity;
  const st = R.stability;
  const pr = R.predictive;
  const ns = R.nextSeason;
  const sumPath = (rows: [number, number][], k: 0 | 1) => rows.reduce((a, x) => a + x[k], 0);

  return (
    <main className="mx-auto w-full max-w-[1280px] px-4 pb-16">
      <article className="mx-auto max-w-[760px]">
        <header className="pt-10 sm:pt-14 pb-6 border-b border-line">
          <p className="eyebrow mb-3 text-accent">{T.eyebrow}</p>
          <h1 className="text-[30px] sm:text-[42px] font-bold tracking-[-0.03em] text-ink leading-[1.15]">{T.title}</h1>
          <p className="text-[18px] text-ink-2 mt-4 leading-relaxed">{T.dek}</p>
          <p className="text-[13px] text-muted mt-5 leading-relaxed">
            <span className="text-ink font-semibold">{T.author}</span> · {T.published(R.published)} · {T.revised(R.revised)} · {T.launched(R.launched)}
          </p>
        </header>

        <aside aria-label={T.revTitle} className="mt-6 border-l-2 border-line-strong pl-4">
          <p className="text-[12px] font-semibold text-ink">{T.revTitle}</p>
          <p className="text-[13px] text-muted mt-1 leading-relaxed">{T.revNote(R.published, R.revised)}</p>
        </aside>

        <section aria-label={T.keyTitle} className="mt-8 card p-5 sm:p-6 bg-accent-soft border-0">
          <h2 className="text-[15px] font-semibold text-ink flex items-center gap-2">
            <Icon name="layers" size={16} className="text-accent" />
            {T.keyTitle}
          </h2>
          <ul className="mt-3 flex flex-col gap-2.5 text-[15px] leading-relaxed text-ink-2 list-disc pl-5">
            {T.key(R).map((k, i) => (
              <li key={i}>
                <Rich text={k} />
              </li>
            ))}
          </ul>
        </section>

        <nav aria-label={T.tocTitle} className="mt-8">
          <p className="text-[12px] font-semibold text-muted uppercase tracking-[0.06em]">{T.tocTitle}</p>
          <ol className="mt-2 grid sm:grid-cols-2 gap-x-6 gap-y-1 text-[14px]">
            {SECTIONS.map((id, i) => (
              <li key={id}>
                <a href={`#${id}`} className="text-ink-2 hover:text-accent transition-colors">
                  <span className="text-muted tnum mr-1">{i + 1}</span>{" "}
                  {titles[i]}
                </a>
              </li>
            ))}
          </ol>
        </nav>

        {/* 1. 같은 점수, 다른 두 공 */}
        <H2 id="same-grade" num={num("same-grade")}>{T.s1Title}</H2>
        {T.s1a(R).map((x, i) => (
          <P key={i}>{x}</P>
        ))}
        <Figure caption={T.pairCaption(R)}>
          <PairBars
            items={[
              { label: m.name, sub: T.pairSub(ptName(m.pt), m.stuff), w: m.w, c: m.c },
              { label: b.name, sub: T.pairSub(ptName(b.pt), b.stuff), w: b.w, c: b.c },
            ]}
            legend={T.pairLegend}
            aria={T.pairAria}
          />
        </Figure>
        <Table
          head={T.caseHead}
          rows={[
            [T.caseRows[0], f1(m.stuff), f1(b.stuff)],
            [T.caseRows[1], sg(m.w), sg(b.w)],
            [T.caseRows[2], sg(m.c), sg(b.c)],
            [T.caseRows[3], r3(m.pi), r3(b.pi)],
            [T.caseRows[4], r3(m.mu), r3(b.mu)],
            [T.caseRows[5], pc(m.whiff), pc(b.whiff)],
            [T.caseRows[6], pc(m.csw), pc(b.csw)],
            [T.caseRows[7], r3(m.xc), r3(b.xc)],
            [T.caseRows[8], pc(m.barrel), pc(b.barrel)],
            [T.caseRows[9], pc(m.gb), pc(b.gb)],
            [T.caseRows[10], f1(m.ev), f1(b.ev)],
            [T.caseRows[11], f1(m.la), f1(b.la)],
            [T.caseRows[12], m.bip, b.bip],
            [T.caseRows[13], m.n, b.n],
          ]}
          caption={T.caseCaption(R)}
        />
        <P>{T.s1b}</P>
        <Table
          head={T.sweeperHead}
          rows={R.cases.sweeperPairs.flat().map((x) => [x.name, f1(x.stuff), sg(x.w), sg(x.c), pc(x.whiff), r3(x.xc), x.bip])}
          sep={[2, 4, 6]}
          caption={T.sweeperCaption}
        />
        <P>{T.s1c(R)}</P>

        {/* 2. 질문 */}
        <H2 id="question" num={num("question")}>{T.s2Title}</H2>
        {T.s2.map((x, i) => (
          <P key={i}>{x}</P>
        ))}

        {/* 3. 데이터 */}
        <H2 id="data" num={num("data")}>{T.s3Title}</H2>
        {T.s3(R).map((x, i) => (
          <P key={i}>{x}</P>
        ))}

        {/* 4. 방법 */}
        <H2 id="method" num={num("method")}>{T.s4Title}</H2>
        <P>{T.s4Intro}</P>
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
        <H3>{T.chinTitle}</H3>
        {T.chin.map((x, i) => (
          <P key={i}>{x}</P>
        ))}
        <figure className="mt-5 card px-5 py-4">
          <div className="flex flex-col gap-1.5 items-center text-center">
            {T.formulaLines.map((x, i) => (
              <p key={i} className={`tnum ${i === 0 ? "text-[16px] sm:text-[18px] text-ink font-semibold" : "text-[14px] sm:text-[15px] text-ink-2"}`}>
                <Rich text={x} />
              </p>
            ))}
          </div>
          <figcaption className="text-[12px] text-muted mt-3 pt-3 border-t border-line leading-relaxed">
            <Rich text={T.formulaNote(R)} />
          </figcaption>
        </figure>
        <Table head={T.quantHead} rows={T.quantRows(R)} align={["l", "l", "l", "l"]} caption={T.quantCaption(R)} />
        <H3>{T.cautionTitle}</H3>
        <ul className="mt-3 flex flex-col gap-2.5 text-[16px] leading-[1.75] text-ink-2 list-disc pl-5">
          {T.cautions.map((x, i) => (
            <li key={i}>
              <Rich text={x} />
            </li>
          ))}
        </ul>

        {/* 5. 검증 */}
        <H2 id="validation" num={num("validation")}>{T.s5Title}</H2>
        <P>{T.valIntro}</P>
        <Table
          head={T.valHead}
          rows={(["chin", "lgbm"] as const).map((k) => [M[k], r3(v.y2026[k].whiff), r3(v.y2026[k].xwobacon), r3(v.y2024[k])])}
          hi={[0]}
          caption={T.valCaption(R)}
        />
        {/* 외부 기준 : FanGraphs Stuff+ · PitchingBot */}
        <H3>{T.benchTitle}</H3>
        <P>{T.benchIntro(R)}</P>
        <Table
          head={T.benchHead}
          rows={(["stuffPlus", "bot", "lgbm", "chin", "w", "c", "pi", "mu"] as const).map((k) => [
            T.benchRows[k],
            ...R.benchmark.within[k].map((x) => ciCell(x)),
          ])}
          hi={[3]}
          sep={[3, 6]}
          dense
          caption={T.benchCaption(R)}
        />
        <P>{T.benchRead(R)}</P>
        <H3>{T.benchPairsTitle}</H3>
        <P>{T.benchPairs1(R)}</P>
        <Table
          head={T.benchPairsHead}
          rows={R.benchmark.pairs.rows.flatMap((p) =>
            [p.w, p.c].map((x, i) => [`${x.name} · ${fgPt(p.pt)}`, T.benchLean[i], x.sp, f1(x.stuff), sg(x.w), sg(x.c), pc(x.whiff), `${r3(x.xc)} (${x.bip})`]),
          )}
          sep={[2, 4]}
          dense
          caption={T.benchPairsCaption(R)}
        />
        <P>{T.benchPairs2(R)}</P>
        <P>{T.benchCase(R)}</P>
        <P>{T.stabIntro}</P>
        <Table
          head={T.stabHead}
          rows={[
            ...(["chin", "lgbm"] as const).map((k) => [M[k], r3(st.forward[k]), r3(pr.forward[k]), r3(st.retro[k]), r3(pr.retro[k])]),
            [T.whiffItself, r3(st.forward.whiff), r3(pr.forward.whiff), r3(st.retro.whiff), r3(pr.retro.whiff)],
          ]}
          hi={[0]}
          caption={T.stabCaption(R)}
        />
        <H3>{T.stabilizeTitle}</H3>
        <P>{T.stabilize1(R)}</P>
        <P>{T.stabilize2}</P>
        <Figure caption={T.curveCaption(R)}>
          <StabilityCurve
            ns={R.curve.ns}
            series={[
              { label: T.curveSeries[0], ...R.curve.stuff },
              { label: T.curveSeries[1], ...R.curve.whiff },
            ]}
            labels={T.curveLabels}
          />
        </Figure>
        <P>{T.stabilize3(R)}</P>
        <H3>{T.headsTitle}</H3>
        <P>{T.heads(R)}</P>
        <H3>{T.pvTitle}</H3>
        <P>{T.pvIntro(R)}</P>
        <Table
          head={T.pvHead}
          rows={R.pathValidity.rows.map((x) => [T.pvLabels[x.key], ciCell(x.pooled), ciCell(x.within)])}
          caption={T.pvCaption(R)}
        />
        <P>{T.pvRead(R)}</P>

        {/* 6. 2026 결과 */}
        <H2 id="findings" num={num("findings")}>{T.s6Title}</H2>
        <H3>{T.sizeTitle}</H3>
        <P>{T.size(R)}</P>
        <Figure caption={T.scatterCaption(R)}>
          <PathScatter
            rows={R.paths}
            base={R.baseGrade}
            highlight={[
              { pitcher: m.id, pt: m.pt },
              { pitcher: b.id, pt: b.pt },
              { pitcher: 676440, pt: "SI" },
              { pitcher: 666200, pt: "SI" },
            ]}
            ptName={ptName}
            labels={{ ...T.scatter, hover: (p) => T.scatter.hover(p, ptName(p.pitch_type)) }}
          />
        </Figure>
        <H3>{T.stableTitle}</H3>
        <P>{T.stable1(R)}</P>
        <Table
          head={T.stableHead}
          rows={[
            [T.stableRows[0], ciCell(ns.whiff.pooled.w, r3), ciCell(ns.whiff.within.w, r3)],
            [T.stableRows[1], ciCell(ns.whiff.pooled.stuff, r3), ciCell(ns.whiff.within.stuff, r3)],
            [T.stableRows[2], ciCell(ns.whiff.pooled.self, r3), ciCell(ns.whiff.within.self, r3)],
            [T.stableRows[3], ciCell(ns.contact.pooled.c, r3), ciCell(ns.contact.within.c, r3)],
            [T.stableRows[4], ciCell(ns.contact.pooled.stuff, r3), ciCell(ns.contact.within.stuff, r3)],
            [T.stableRows[5], ciCell(ns.contact.pooled.self, r3), ciCell(ns.contact.within.self, r3)],
          ]}
          sep={[3]}
          caption={T.stableCaption(R)}
        />
        <P>{T.stable2(R)}</P>
        <H3>{T.compTitle}</H3>
        <P>{T.comp1(R)}</P>
        <P>{T.comp2(R)}</P>
        <P>{T.comp3}</P>
        <Figure caption={T.tercileCaption(R)}>
          <TercilePanels
            aria={T.tercileAria}
            panels={[
              {
                title: T.tercilePanels[0],
                unit: (x) => sg(x * 100),
                rows: R.sameGrade.terciles.whiff.map((c, i) => ({ label: T.tercileLabels[i], v: c[0], lo: c[1], hi: c[2] })),
              },
              {
                title: T.tercilePanels[1],
                unit: (x) => `${x >= 0 ? "+" : "−"}${r3(Math.abs(x))}`,
                rows: R.sameGrade.terciles.xc.map((c, i) => ({ label: T.tercileLabels[i], v: c[0], lo: c[1], hi: c[2] })),
              },
            ]}
          />
        </Figure>
        <P>{T.comp4(R)}</P>
        <H3>{T.leadersTitle}</H3>
        <div className="mt-5 grid gap-4">
          <Leaders rows={R.leadersWhiff} title={T.whiffLeaders} sub={T.leadersSub} focus="w" />
          <Leaders rows={R.leadersContact} title={T.contactLeaders} sub={T.leadersSub} focus="c" />
        </div>
        <P>{T.leadersNote}</P>
        <P>{T.findRead}</P>

        {/* 7. 물리량 */}
        <H2 id="physics" num={num("physics")}>{T.s7Title}</H2>
        <P>{T.s7a}</P>
        <Table
          head={T.factorHead}
          rows={[
            ...R.cases.factors.meyer.map((x, i) => [gName(i), sg(x[0]), sg(x[1]), sg(R.cases.factors.bassitt[i][0]), sg(R.cases.factors.bassitt[i][1])]),
            [
              T.totalLabel,
              sg(sumPath(R.cases.factors.meyer, 0)),
              sg(sumPath(R.cases.factors.meyer, 1)),
              sg(sumPath(R.cases.factors.bassitt, 0)),
              sg(sumPath(R.cases.factors.bassitt, 1)),
            ],
          ]}
          sep={[R.cases.factors.meyer.length]}
          caption={T.factorCaption}
        />
        <Table
          head={T.physHead}
          wrapFirst
          rows={(["velo", "ivb", "hb", "vaa", "spin", "arm", "ext", "dv", "divb", "dhb"] as const).map((k, i) => {
            const a = R.cases.physics.meyer[k], c = R.cases.physics.bassitt[k];
            const fmt = (x: number) => (k === "spin" ? x.toLocaleString("en-US") : f1(x));
            return [T.physRows[i], fmt(a), fmt(c)];
          })}
          caption={T.physCaption}
        />
        <P>{T.s7b(R)}</P>
        <P>{T.s7c(R)}</P>
        <H3>{T.interTitle}</H3>
        <Table
          head={T.interHead}
          rows={R.interactions.map((x) => [x.set.length === 1 ? T.within(gName(x.set[0])) : x.set.map(gName).join(" × "), r3(x.abs).replace(/^\./, "0.")])}
          caption={T.interCaption}
        />

        {/* 8. 싱커 */}
        <H2 id="sinkers" num={num("sinkers")}>{T.s8Title}</H2>
        <blockquote className="mt-4 border-l-2 border-accent pl-4 text-[18px] leading-relaxed text-ink font-medium">{T.s8Quote}</blockquote>
        <P>{T.s8a(R)}</P>
        <Table
          head={T.ptHead}
          rows={R.pitchTypes.map((x) => [ptName(x.pt), f1(x.stuff), sg(x.w), sg(x.c), pc(x.whiff), pc(x.foul), r3(x.xc), pc(x.gb), x.rvSw.toFixed(2), sg(x.bias)])}
          hi={[R.pitchTypes.findIndex((x) => x.pt === "SI")]}
          dense
          caption={T.ptCaption}
        />
        <P>{T.s8b(R)}</P>
        <P>{T.s8out(R)}</P>
        <Table
          head={T.byTypeHead}
          rows={R.benchmark.byType.map((x) => [fgPt(x.pt), ...[x.chin, x.lgbm, x.sp, x.whiff, x.xc, x.rv].map((c) => Math.round(c[0] * 100))])}
          hi={[R.benchmark.byType.findIndex((x) => x.pt === "SI")]}
          dense
          caption={T.byTypeCaption(R)}
        />
        <P>{T.s8c(R)}</P>
        <P>{T.s8d(R)}</P>
        <Table
          head={T.sinkerHead}
          rows={R.sinkersBest.map((x) => [x.name, f1(x.stuff), r2(x.stuffPct), sg(x.c), r2(x.muPct), pc(x.whiff), r3(x.xc), pc(x.gb), x.bip])}
          dense
          caption={T.sinkerCaption(R)}
        />
        <P>{T.s8e}</P>

        {/* 9. 반례 */}
        <H2 id="counter" num={num("counter")}>{T.s9Title}</H2>
        <P>{T.s9a(R)}</P>
        <Table
          head={T.ceHead}
          rows={R.counter.rows.map((x) => [
            `${x.name} · ${ptName(x.pt)}`,
            sg(x.c),
            x.bip,
            `${r3(x.xc)} (${r3(x.lo)}–⁠${r3(x.hi)})`,
            r3(x.exp),
            sg(x.z),
            `${r3(x.xc25)} (${x.bip25})`,
          ])}
          sep={[4]}
          dense
          caption={T.ceCaption(R)}
        />
        <ul className="mt-5 flex flex-col gap-2.5 text-[16px] leading-[1.75] text-ink-2 list-disc pl-5">
          {T.ceItems(R).map((x, i) => (
            <li key={i}>
              <b className="text-ink">{x[0]}</b> <Rich text={x[1]} />
            </li>
          ))}
        </ul>
        <P>{T.s9b}</P>

        {/* 10. 결론 */}
        <H2 id="conclusion" num={num("conclusion")}>{T.conclTitle}</H2>
        {T.concl(R).map((x, i) => (
          <P key={i}>{x}</P>
        ))}

        {/* 11. 한계 */}
        <H2 id="limits" num={num("limits")}>{T.limitTitle}</H2>
        <ul className="mt-3 flex flex-col gap-2.5 text-[16px] leading-[1.75] text-ink-2 list-disc pl-5">
          {T.limits(R).map((x, i) => (
            <li key={i}>
              <Rich text={x} />
            </li>
          ))}
        </ul>

        {/* 11. 재현 */}
        <H2 id="reproduce" num={num("reproduce")}>{T.reproTitle}</H2>
        <P>{T.repro(R)}</P>
        <ul className="mt-4 flex flex-col gap-2 text-[15px]">
          {T.links.map(([label, href]) => (
            <li key={href}>
              <a
                href={href}
                className="text-accent-ink hover:underline inline-flex items-center gap-1.5"
                {...(href.startsWith("http") ? { target: "_blank", rel: "noopener noreferrer" } : {})}
              >
                <Icon name="chevronRight" size={14} />
                {label}
              </a>
            </li>
          ))}
        </ul>
        <h3 className="text-[15px] font-semibold text-ink mt-8">{T.refsTitle}</h3>
        <ol className="mt-2 flex flex-col gap-1.5 text-[13px] text-ink-2 list-decimal pl-5 leading-relaxed">
          {T.refs.map(([label, href]) => (
            <li key={href} className="break-words">
              {label}{" "}
              <a href={href} target="_blank" rel="noopener noreferrer" className="text-accent-ink hover:underline break-all">
                {href.replace(/^https:\/\//, "")}
              </a>
            </li>
          ))}
        </ol>
        <div className="mt-10 card px-5 py-4">
          <p className="text-[12px] text-muted font-medium">{T.citeTitle}</p>
          <p className="text-[13px] text-ink-2 mt-1.5 leading-relaxed break-words">{T.cite(R.published, R.revised)}</p>
        </div>
      </article>
    </main>
  );
}
