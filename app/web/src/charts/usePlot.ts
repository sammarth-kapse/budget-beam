// Renders an Observable Plot chart into a div at the div's width, again on resize.
import { useEffect, useLayoutEffect, useRef, useState, type DependencyList } from "react";
import { COLORS } from "@/lib/data";

export function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(Math.floor(el.getBoundingClientRect().width));
    const ro = new ResizeObserver(([e]) => setWidth(Math.floor(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/** Keep the axis titles and the 1× reference legible even when ticks crowd the axis. */
function fitAxisTicks(chart: Element) {
  const axis = (part: string) => chart.querySelectorAll<SVGTextElement>(
    `[aria-label="x-axis ${part}"] text, [aria-label="y-axis ${part}"] text`);
  const ticks = [...axis("tick label")];
  ticks.sort((a, b) => Number(b.textContent === "1×") - Number(a.textContent === "1×"));
  const boxes = [...axis("label")].map(label => label.getBoundingClientRect());
  const frame = chart.getBoundingClientRect();
  for (const tick of ticks) {
    const box = tick.getBoundingClientRect();
    // Crowded: closer than 4 px side by side and overlapping by over 1 px vertically (as the
    // e2e text check), so an axis title just under a row of ticks hides none of them.
    const crowded = box.left < frame.left || box.right > frame.right || boxes.some(other =>
      box.left < other.right + 4 && box.right + 4 > other.left &&
      Math.min(box.bottom, other.bottom) - Math.max(box.top, other.top) > 1);
    tick.style.visibility = crowded ? "hidden" : "";
    if (!crowded) boxes.push(box);
  }
}

export function usePlot(make: (width: number) => Element | null, deps: DependencyList, {fitTicks = false} = {}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  useEffect(() => {
    const el = ref.current;
    if (!el || width <= 0) return;
    const chart = make(width);
    el.replaceChildren(...(chart ? [chart] : []));
    const fit = () => { if (chart) fitAxisTicks(chart); };
    if (fitTicks) {
      fit();
      document.fonts.addEventListener("loadingdone", fit);
    }
    return () => {
      chart?.remove();
      if (fitTicks) document.fonts.removeEventListener("loadingdone", fit);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [width, fitTicks, ...deps]);
  return ref;
}

/** Log ticks with leading digit 1, 2 or 5 inside the domain (fewer when crowded). */
export function logTicks([lo, hi]: [number, number], max = 9): number[] {
  const out: number[] = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= lo && v <= hi) out.push(v);
    }
  }
  if (out.length < 4) {  // a narrow range: every leading digit
    const all: number[] = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      for (let m = 1; m <= 9; m++) if (m * 10 ** e >= lo && m * 10 ** e <= hi) all.push(m * 10 ** e);
    }
    return all.length > 5 ? all.filter((v) => [1, 2, 3, 5].includes(Number(String(v)[0]))) : all;
  }
  return out.length > max ? out.filter((v) => !String(v).startsWith("2")) : out;
}

export const FONT = { fontFamily: '"IBM Plex Sans", system-ui, sans-serif', fontSize: "13px", background: "transparent", color: COLORS.ink, overflow: "visible" };
