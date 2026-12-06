"use client";
import { pct } from "@/components/Panels";
import { STYLE_KEYS, type PatternItem } from "@/lib/pattern";
import { useT } from "@/lib/i18n";
import { type Pctl, styleTags } from "./style";

/** 투수 카드 안 : 스타일 태그 + 결정구 + 수치 5개 (리그 백분위 위치) */
export default function StyleBlock({ it, pc, med }: { it: PatternItem; pc: Pctl; med: (number | null)[] }) {
  const tt = useT();
  const t = tt.pattern.style;
  if (!it.st) return null;
  const tags = styleTags(it, pc);
  const [, , , , , put, kShare, putWh] = it.st;
  return (
    <div className="flex flex-col gap-4">
      {(tags.length > 0 || put) && (
        <ul className="flex flex-wrap gap-2" aria-label={t.title}>
          {put && (
            <li className="rounded-full bg-accent-soft text-accent-ink px-3 py-1 text-[13px] font-semibold" title={putWh !== null ? t.putawayWh(pct(putWh, 0)) : undefined}>
              {t.putaway(tt.pattern.pt[put] ?? put, pct(kShare, 0))}
            </li>
          )}
          {tags.map((k) => (
            <li key={k} className="rounded-full bg-surface-2 text-ink px-3 py-1 text-[13px] font-medium">
              {t.tags[k]}
            </li>
          ))}
        </ul>
      )}
      <dl className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-x-5 gap-y-4">
        {STYLE_KEYS.map((k, j) => {
          const v = it.st![j] as number | null;
          const p = pc[k](v);
          return (
            <div key={k} className="min-w-0" title={t.hints[k]}>
              <dt className="text-xs text-muted truncate">{t.labels[k]}</dt>
              <dd className="mt-1">
                <span className="text-[20px] num text-ink leading-none">{pct(v)}</span>
                {p !== null && (
                  <>
                    <span className="relative block h-1 rounded-full bg-surface-3 mt-2.5" role="img" aria-label={t.pctl(p)}>
                      <span className="absolute top-0 bottom-0 w-px bg-axis left-1/2" aria-hidden="true" />
                      <span className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full bg-ink-2 ring-2 ring-[var(--surface)]" style={{ left: `${Math.min(97, Math.max(3, p))}%` }} />
                    </span>
                    <span className="flex justify-between text-[11px] text-muted mt-1.5 tnum">
                      <span>{t.pctl(p)}</span>
                      <span className="hidden sm:inline">{t.lgMed(pct(med[j], 0))}</span>
                    </span>
                  </>
                )}
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}
