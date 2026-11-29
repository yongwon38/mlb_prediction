"use client";
import { useEffect, useRef, useState } from "react";

/**
 * 컨테이너 실제 너비(px). SVG 차트의 viewBox 너비로 써서 모바일에서 글자가 축소되지 않게 한다.
 * max 보다 넓은 화면은 max 로 고정 (기존처럼 viewBox 비율대로 확대), 첫 렌더(SSR)는 max.
 */
export function useChartWidth(max = 560, min = 280) {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(max);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const cw = el.clientWidth;
      if (cw > 0) setW(Math.max(min, Math.min(max, Math.round(cw))));
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [max, min]);
  return [ref, w] as const;
}

/** 좁은 화면(모바일) 여부 : lg(1024px) 미만이면 2단 레이아웃이 1단으로 쌓인다 */
export const isStacked = () => typeof window !== "undefined" && !window.matchMedia("(min-width: 1024px)").matches;

/** 1단으로 쌓인 화면에서만 요소로 부드럽게 스크롤 (목록에서 고른 뒤 아래 상세로 이동) */
export function scrollIntoViewIfStacked(el: HTMLElement | null) {
  if (!el || !isStacked()) return;
  requestAnimationFrame(() => el.scrollIntoView({ behavior: "smooth", block: "start" }));
}
