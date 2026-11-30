// Speedup at each recall target, one line per series, intervals as error bars. A point with
// no interval is a hollow marker labelled "no interval"; an out-of-range target is a gap
// with a small "out of range" label, never a point. Values come from records only.
import type { ReactNode } from "react";
import * as Plot from "@observablehq/plot";
import { COLORS, interval, targetLabel, times, type Shape } from "@/lib/data";
import type { CurvePoint, CurveSeries } from "@/lib/curves";
import { Swatch, plotSymbol } from "@/components/Glyph";
import { FONT, usePlot } from "./usePlot";

interface Drawn extends CurvePoint { series: string; label: string; segment: string; v: number; lo: number | null; hi: number | null; hollow: boolean }

const MARGIN = { top: 30, right: 84, bottom: 40, left: 72 };

/** `gapsAt`: "top" puts gap labels above the plot area; "one" starts them at the gap's own
 * target, just below the 1× line (the y axis gains room for two lines there). */
export function TargetCurve({series, targets, selected, height = 300, yLabel, shape = () => "circle", testId, caption, gapsAt = "top"}: {
  series: CurveSeries[]; targets: number[]; selected?: number; height?: number; yLabel: string;
  shape?: (s: CurveSeries) => Shape; testId: string; caption?: ReactNode; gapsAt?: "top" | "one";
}) {
  const drawn: Drawn[] = series.flatMap(s => {
    let segment = 0;
    return s.points.flatMap(p => {
      if (p.status !== "recorded" || !p.value) { segment++; return []; }
      const [v, lo, hi] = p.value;
      return [{...p, series: s.id, label: s.label, segment: `${s.id}-${segment}`, v, lo, hi, hollow: lo === null || hi === null}];
    });
  });
  const gaps = targets.flatMap(t => {
    const out = series.filter(s => s.points.find(p => p.target === t)?.status !== "recorded");
    if (!out.length) return [];
    const words = out.every(s => s.points.find(p => p.target === t)?.status === "out of range") ? "out of range" : "no record";
    return [{target: t, text: out.length === series.length || series.length < 3 ? words : `${out.map(s => s.short).join(", ")}: ${words}`}];
  });
  const values = drawn.flatMap(d => [d.v, d.lo ?? d.v, d.hi ?? d.v]);
  const yDomain: [number, number] = [Math.min(1, ...values) * (gapsAt === "one" && gaps.length ? 0.8 : 0.9), Math.max(1, ...values) * 1.04];
  const offset = (id: string) => {
    const i = series.findIndex(s => s.id === id);
    return (i - (series.length - 1) / 2) * (series.length > 2 ? 5 : 8);
  };
  const noInterval = targets.flatMap(t => {
    const hollow = drawn.filter(d => d.target === t && d.hollow);
    return hollow.length ? [{target: t, v: Math.min(...hollow.map(d => d.v))}] : [];
  });
  const ref = usePlot(width => {
    const marks: Plot.Markish[] = [
      Plot.ruleY([1], {stroke: COLORS.muted, strokeWidth: 1.5}),
      selected !== undefined ? Plot.ruleX([selected], {stroke: COLORS.control, strokeWidth: 1, strokeDasharray: "2 3"}) : null,
      // Gap labels sit above the plot area, clear of the 1× rule and the axis, or just above the 1× rule.
      gapsAt === "one"
        ? Plot.text(gaps, {x: "target", y: 1, text: "text", dx: -8, dy: 9, textAnchor: "start", lineAnchor: "top", lineWidth: 11,
          fill: COLORS.muted, fontSize: 12, stroke: COLORS.surface, strokeWidth: 4, paintOrder: "stroke"})
        : Plot.text(gaps, {x: "target", y: yDomain[1], text: "text", dy: -10, fill: COLORS.muted, fontSize: 12, lineAnchor: "bottom"}),
    ];
    for (const s of series) {
      const mine = drawn.filter(d => d.series === s.id);
      const dx = offset(s.id);
      const symbol = plotSymbol(shape(s));
      marks.push(
        Plot.line(mine, {x: "target", y: "v", z: "segment", stroke: s.color, strokeWidth: 2, strokeDasharray: s.dashed ? "6 4" : undefined, dx}),
        Plot.ruleX(mine.filter(d => !d.hollow), {x: "target", y1: "lo", y2: "hi", stroke: s.color, strokeWidth: 2, strokeOpacity: 0.55, dx}),
        Plot.dot(mine, {x: "target", y: "v", symbol, r: shape(s) === "beam" ? 7.5 : 5.5, dx,
          fill: (d: Drawn) => d.hollow ? COLORS.surface : s.color, stroke: (d: Drawn) => d.hollow ? s.color : COLORS.surface,
          strokeWidth: (d: Drawn) => d.hollow ? 2 : 1.5,
          title: (d: Drawn) => `${s.label} at ${targetLabel(d.target)}: ${times(d.v)}${d.hollow ? " (no interval)" : ` [${interval([d.v, d.lo, d.hi])}]`}`}),
      );
    }
    marks.push(Plot.text(noInterval, {x: "target", y: "v", text: () => "no interval", dx: 12, dy: 14, textAnchor: "start", fill: COLORS.muted, fontSize: 12,
      stroke: COLORS.surface, strokeWidth: 4, paintOrder: "stroke"}));
    return Plot.plot({
      width, height, marginTop: MARGIN.top, marginRight: MARGIN.right, marginBottom: MARGIN.bottom, marginLeft: MARGIN.left, style: FONT,
      x: {domain: [targets[0] - 0.006, targets[targets.length - 1] + 0.006], ticks: targets, tickFormat: (t: number) => targetLabel(t),
        label: "recall target (mean recall@10 on all test queries)", labelAnchor: "center", labelArrow: "none", labelOffset: 34},
      y: {domain: yDomain, grid: true, ticks: 6, tickFormat: (v: number) => `${Number(v.toFixed(2))}×`,
        label: yLabel, labelAnchor: "center", labelArrow: "none", labelOffset: 60},
      r: {type: "identity"},
      marks,
    });
  }, [series, targets, selected, height, yLabel, gapsAt]);
  return <div className="w-full">
    <ul className="flex flex-wrap gap-x-6 gap-y-1 px-1 pb-2 text-sm" data-testid={`${testId}-legend`}>
      {series.map(s => <li key={s.id} className="inline-flex items-center gap-2" data-series={s.id}>
        <svg width="30" height="12" aria-hidden="true" className="shrink-0">
          <line x1="1" x2="29" y1="6" y2="6" stroke={s.color} strokeWidth="2" strokeDasharray={s.dashed ? "6 4" : undefined} />
        </svg>
        <Swatch shape={shape(s)} color={s.color} hollow={false} size={14} />
        <span>{s.label}</span>
      </li>)}
      {drawn.some(d => d.hollow) && <li className="inline-flex items-center gap-2 text-muted"><Swatch shape="circle" color={COLORS.muted} hollow size={14} />no interval</li>}
    </ul>
    <div ref={ref} className="plot w-full" style={{height}} data-testid={testId} role="img"
      data-points={drawn.map(d => `${d.series}@${targetLabel(d.target)}=${d.v.toFixed(4)}${d.hollow ? ":hollow" : ""}`).join(",")}
      data-gaps={gaps.map(g => `${targetLabel(g.target)}:${g.text}`).join(",")}
      data-selected={selected === undefined ? "" : targetLabel(selected)}
      aria-label={`${yLabel} at each recall target: ${series.map(s => s.label).join("; ")}`} />
    {caption}
    <details className="mt-2 text-sm text-muted">
      <summary className="w-fit cursor-pointer">Values</summary>
      <div className="overflow-x-auto"><table className="data-table mt-2" data-testid={`${testId}-table`}>
        <thead><tr><th scope="col">Series</th>{targets.map(t => <th key={t} scope="col" className="num">{targetLabel(t)}</th>)}</tr></thead>
        <tbody>{series.map(s => <tr key={s.id}><th scope="row" className="!bg-transparent font-normal text-ink">{s.label}</th>
          {targets.map(t => {
            const p = s.points.find(q => q.target === t);
            return <td key={t} className="num">{p?.status === "recorded" && p.value ? `${times(p.value[0])}${p.value[1] === null ? " (no interval)" : ` [${interval(p.value)}]`}` : p?.status ?? "no record"}</td>;
          })}</tr>)}</tbody>
      </table></div>
    </details>
  </div>;
}
