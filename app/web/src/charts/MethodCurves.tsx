// Methods across recall targets (UI-3b): each method's own recorded row at every target
// (doc.targets[t].recorded.rows), as a ratio against plain search in that row's own run:
// time speedup over the fastest plain search, or counted distances against fixed ef. Never
// absolute ms: rows come from different quiet runs. A gap says why it is a gap, in the
// record's words; a value with no interval is a hollow marker with no error bar.
import { useMemo, useState } from "react";
import * as Plot from "@observablehq/plot";
import type { Doc, Method, RecordedRow } from "@/lib/types";
import { COLORS, STYLE, TARGET_KEYS, interval, targetLabel, times, type Mode } from "@/lib/data";
import { Swatch, plotSymbol } from "@/components/Glyph";
import { Badge } from "@/components/ui/card";
import { screenText } from "@/lib/wording";
import { comparisonName } from "./SpeedupChart";
import { FONT, usePlot, useWidth } from "./usePlot";

export const DEFAULT_METHODS: Method[] = ["budget_beam", "one_shot_best", "fixed"];
const MARGIN = { top: 18, right: 120, bottom: 40, left: 72 };
const HEIGHT = 320;

export interface MethodPoint { target: number; value: [number, number | null, number | null] | null; status: string }

/** The row's value in `mode`, or why there is none (the record's own status words). */
export function pointOf(row: RecordedRow | undefined, mode: Mode, target: number): MethodPoint {
  if (!row || row.status === "no record") return { target, value: null, status: "no record" };
  if (row.method === "oracle" && mode === "time") return { target, value: null, status: "distances only" };
  const m = mode === "time" ? row.time : row.dist;
  if (row.status !== "recorded" && !(m && m.in_range && m.ratio)) return { target, value: null, status: screenText(row.status) };
  if (!m || !m.in_range) return { target, value: null, status: "out of range" };
  if (!m.ratio) return { target, value: null, status: "no record" };
  return { target, value: [m.ratio[0], m.ratio[1] ?? null, m.ratio[2] ?? null], status: "recorded" };
}

/** A gap's short label in the chart; its full status is in the line under the strip. */
function short(status: string): string {
  if (/^not timed/i.test(status)) return "not timed";
  if (/^not run for this graph/i.test(status)) return "not run";
  return status;
}

export function MethodCurves({ doc, mode, target }: { doc: Doc; mode: Mode; target: string }) {
  const targets = useMemo(() => TARGET_KEYS.map(Number), []);
  const methods = useMemo(() => {
    const seen: Method[] = [];
    for (const key of TARGET_KEYS) for (const r of doc.targets[key]?.recorded.rows ?? []) if (!seen.includes(r.method)) seen.push(r.method);
    return [...seen.filter(m => m === "budget_beam"), ...seen.filter(m => m !== "budget_beam")];
  }, [doc]);
  // Defaults return on reload: nothing is stored.
  const [chosen, setChosen] = useState<Set<Method>>(() => new Set(DEFAULT_METHODS));
  const shown = methods.filter(m => m === "budget_beam" || (chosen.has(m) && m !== "fixed"));
  const fixedLine = chosen.has("fixed");
  const series = useMemo(() => shown.map(m => ({
    method: m,
    points: TARGET_KEYS.map((key, i) => pointOf(doc.targets[key]?.recorded.rows.find(r => r.method === m), mode, targets[i])),
  })), [shown.join(","), doc, mode, targets]); // eslint-disable-line react-hooks/exhaustive-deps
  const record = doc.targets[target];
  const name = (m: Method) => comparisonName(m, m === "one_shot_chosen" || m === "one_shot_best" ? undefined : record);

  type Drawn = { method: Method; target: number; v: number; lo: number | null; hi: number | null; hollow: boolean; segment: string };
  const drawn: Drawn[] = series.flatMap(s => {
    let segment = 0;
    return s.points.flatMap(p => {
      if (!p.value) { segment++; return []; }
      const [v, lo, hi] = p.value;
      return [{ method: s.method, target: p.target, v, lo, hi, hollow: lo === null || hi === null, segment: `${s.method}-${segment}` }];
    });
  });
  const gaps = series.flatMap(s => s.points.filter(p => !p.value).map(p => ({ method: s.method, target: p.target, status: p.status })));
  const values = drawn.flatMap(d => [d.v, d.lo ?? d.v, d.hi ?? d.v]);
  const yDomain: [number, number] = [Math.min(1, ...values) * 0.94, Math.max(1, ...values) * 1.04];
  const offset = (m: Method) => {
    const i = shown.indexOf(m);
    return (i - (shown.length - 1) / 2) * Math.min(7, 22 / Math.max(1, shown.length - 1));
  };

  const ref = usePlot(width => {
    const marks: Plot.Markish[] = [
      Plot.ruleX([Number(target)], { ariaLabel: () => "selected recall target", stroke: COLORS.control, strokeWidth: 1, strokeDasharray: "2 3" }),
      fixedLine ? Plot.ruleY([1], { stroke: STYLE.fixed.color, strokeWidth: 2 }) : null,
      fixedLine ? Plot.text([1], { x: targets[targets.length - 1], y: 1, text: () => "Fixed ef (plain search) · 1×", dx: 22, textAnchor: "start",
        lineWidth: 7, lineHeight: 1.15, fill: COLORS.ink, fontSize: 12 }) : null,
    ];
    for (const s of series) {
      const style = STYLE[s.method];
      const mine = drawn.filter(d => d.method === s.method);
      const dx = offset(s.method);
      const ours = s.method === "budget_beam";
      const color = s.method === "oracle" ? COLORS.ink : style.color;
      marks.push(
        Plot.line(mine, { x: "target", y: "v", z: "segment", stroke: color, strokeWidth: ours ? 2.5 : 1.75, strokeDasharray: style.tuned ? "5 3" : undefined, dx }),
        Plot.ruleX(mine.filter(d => !d.hollow), { x: "target", y1: "lo", y2: "hi", stroke: color, strokeWidth: 2, strokeOpacity: 0.5, dx }),
        Plot.dot(mine, { x: "target", y: "v", symbol: plotSymbol(style.shape), r: ours ? 7.5 : 5.5, dx,
          fill: (d: Drawn) => (d.hollow || style.hollow ? COLORS.surface : color), stroke: (d: Drawn) => (d.hollow || style.hollow ? color : COLORS.surface),
          strokeWidth: (d: Drawn) => (d.hollow || style.hollow ? 2 : 1.5),
          title: (d: Drawn) => `${name(s.method)} at ${targetLabel(d.target)}: ${times(d.v)}${d.hollow ? " (no interval)" : ` [${interval([d.v, d.lo, d.hi])}]`}` }),
      );
    }
    return Plot.plot({
      width, height: HEIGHT, marginTop: MARGIN.top, marginRight: MARGIN.right, marginBottom: MARGIN.bottom, marginLeft: MARGIN.left, style: FONT,
      x: { domain: [targets[0] - 0.006, targets[targets.length - 1] + 0.006], ticks: targets, tickFormat: (t: number) => targetLabel(t),
        label: "recall target (mean recall@10 on all test queries)", labelAnchor: "center", labelArrow: "none", labelOffset: 34 },
      y: { domain: yDomain, grid: true, ticks: 6, tickFormat: (v: number) => `${Number(v.toFixed(2))}×`,
        label: mode === "time" ? "Time speedup vs fastest plain search (×)" : "Distance saving vs fixed ef (×)", labelAnchor: "center", labelArrow: "none", labelOffset: 60 },
      r: { type: "identity" },
      marks,
    });
  }, [series, target, fixedLine, mode, targets]);

  // The gaps, one lane per shown method with any, aligned to the chart's x positions.
  const [laneRef, laneWidth] = useWidth<HTMLDivElement>();
  const xPx = (t: number) => {
    const [d0, d1] = [targets[0] - 0.006, targets[targets.length - 1] + 0.006];
    return MARGIN.left + ((t - d0) / (d1 - d0)) * (laneWidth - MARGIN.left - MARGIN.right);
  };
  const gapMethods = shown.filter(m => gaps.some(g => g.method === m));
  const gapLines = gapMethods.map(m => {
    const byStatus = new Map<string, number[]>();
    for (const g of gaps.filter(g => g.method === m)) byStatus.set(g.status, [...(byStatus.get(g.status) ?? []), g.target]);
    return { method: m, text: [...byStatus].map(([status, ts]) => `${ts.map(targetLabel).join(", ")} ${status}`).join("; ") };
  });

  const toggle = (m: Method) => setChosen(current => {
    const next = new Set(current);
    if (next.has(m)) next.delete(m); else next.add(m);
    return next;
  });

  return <div data-testid="method-curves" data-mode={mode}>
    <fieldset className="mb-2">
      <legend className="sr-only">Methods shown</legend>
      <div className="flex flex-wrap gap-1" data-testid="method-picker">{methods.map(m => {
        const style = STYLE[m];
        const on = m === "budget_beam" || chosen.has(m);
        return <button key={m} type="button" className="choice inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-left text-sm motion-reduce:transition-none"
          data-testid={`pick-${m}`} aria-pressed={on} disabled={m === "budget_beam"} title={m === "budget_beam" ? "Always shown" : undefined} onClick={() => toggle(m)}>
          <Swatch shape={m === "oracle" ? "circle" : style.shape} color={m === "oracle" ? COLORS.ink : style.color} hollow={style.hollow || m === "oracle"} dim={!on} />
          <span>{m === "fixed" ? "Fixed ef (plain search) · 1× line" : name(m)}</span>
          {style.tuned && <Badge tone="tuned">tuned</Badge>}
        </button>;
      })}</div>
    </fieldset>
    <div ref={ref} className="plot w-full" style={{ height: HEIGHT }} data-testid="method-chart" role="img"
      data-shown={shown.join(",")} data-fixed-line={fixedLine ? "1" : "0"}
      data-points={drawn.map(d => `${d.method}@${targetLabel(d.target)}=${d.v.toFixed(4)}${d.hollow ? ":hollow" : ""}`).join(",")}
      data-gaps={gaps.map(g => `${g.method}@${targetLabel(g.target)}:${g.status}`).join(",")}
      aria-label={`${mode === "time" ? "Time speedup over the fastest plain search" : "Distance saving against fixed ef"} at each recall target: ${shown.map(name).join("; ")}`} />
    <div ref={laneRef} className="w-full overflow-hidden" data-testid="method-gaps">
      {laneWidth > 0 && gapMethods.map(m => <div key={m} className="relative h-6 border-t border-line/60 text-sm text-muted" data-method={m}>
        <span className="absolute inset-y-0 left-0 flex items-center" style={{ width: MARGIN.left - 8 }} title={name(m)}>
          <Swatch shape={m === "oracle" ? "circle" : STYLE[m].shape} color={m === "oracle" ? COLORS.ink : STYLE[m].color} hollow={STYLE[m].hollow || m === "oracle"} size={14} />
        </span>
        {gaps.filter(g => g.method === m).map(g => <span key={g.target} className="absolute inset-y-0 flex -translate-x-1/2 items-center whitespace-nowrap text-xs"
          style={{ left: xPx(g.target) }} title={`${name(m)} at ${targetLabel(g.target)}: ${g.status}`} data-gap={`${targetLabel(g.target)}:${g.status}`}>{short(g.status)}</span>)}
      </div>)}
    </div>
    {gapLines.length > 0 && <ul className="mt-2 space-y-0.5 text-sm text-muted" data-testid="method-gap-notes">
      {gapLines.map(l => <li key={l.method} data-method={l.method}>{name(l.method)}: {l.text}.</li>)}
    </ul>}
    <p className="mt-2 text-sm text-muted" data-testid="method-curves-note">
      {mode === "time" ? "Each point is that method's own record at that target, against plain search in the same timed run."
        : "Each point is that method's own record at that target, against fixed ef's counted distances in the same run."}
      {drawn.some(d => d.hollow) && " A hollow marker with no bar has no interval."}
    </p>
  </div>;
}
