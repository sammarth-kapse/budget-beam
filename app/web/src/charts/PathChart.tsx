// One query's search path: tie-aware recall against distances computed (or cumulative
// time at each checkpoint, live), with every shown method's stop. Observable Plot.
import * as Plot from "@observablehq/plot";
import type { Method } from "@/lib/types";
import { COLORS, STYLE } from "@/lib/data";
import { MATCH_NOTE } from "@/lib/wording";
import { FONT, logTicks, usePlot } from "./usePlot";
import { plotSymbol } from "@/components/Glyph";

/** Shared with the decision strip so the two x axes line up. */
export const MARGIN = { left: 64, right: 88 };

/** `saved`: a second run of the same query drawn behind the first (dashed, lighter, hollow markers). */
export interface Series { name: string; dash: string; points: { x: number; recall: number }[]; saved?: boolean }
export interface Marker { method: Method; series: string; x: number; recall: number; key?: string; saved?: boolean }
export interface Band { x1: number; x2: number; loss: boolean }

/** Drawn back to front: the oracle's tick, other rules, then fixed ef and Budget Beam. */
const ORDER: Method[] = ["oracle", "fixed", "patience", "recall_target", "one_shot_staged", "one_shot",
  "one_shot_cap256", "one_shot_chosen", "one_shot_best", "fixed_matched", "budget_beam"];

const HATCH = `<defs>
  <pattern id="hatch-saved" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <rect width="9" height="9" fill="${COLORS.chrome}"/><line x1="0" y1="0" x2="0" y2="9" stroke="var(--hatch-saved)" stroke-width="2"/></pattern>
  <pattern id="hatch-loss" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
    <rect width="8" height="8" fill="${COLORS.chrome}"/><line x1="0" y1="0" x2="0" y2="8" stroke="var(--hatch-loss)" stroke-width="1.4"/><line x1="0" y1="0" x2="8" y2="0" stroke="var(--hatch-loss)" stroke-width="1.4"/></pattern>
</defs>`;

export function yLow(series: Series[]): number {
  const min = Math.min(...series.flatMap((s) => s.points.map((p) => p.recall)));
  return Math.max(0, Math.min(0.5, Math.floor(min * 10 - 0.5) / 10));
}

export function PathChart({ series, markers, checkpoints, band, domain, xLabel, xFormat, k, height, testId = "path-chart", axis }: {
  series: Series[]; markers: Marker[]; checkpoints?: { x: number; recall: number }[]; band?: Band | null;
  domain: [number, number]; xLabel: string; xFormat: (v: number) => string; k: number; height: number; testId?: string; axis: string;
}) {
  const low = Math.min(yLow(series), ...markers.map(m => m.recall));
  const yTicks: number[] = [];
  for (let v = low; v <= 1.0001; v += 0.1) yTicks.push(Math.round(v * 10) / 10);
  const sorted = [...markers].sort((a, b) => ORDER.indexOf(a.method) - ORDER.indexOf(b.method));
  const oracles = sorted.filter((m) => m.method === "oracle" && !m.saved);
  const dots = sorted.filter((m) => m.method !== "oracle" && !m.saved);
  const savedDots = sorted.filter((m) => m.method !== "oracle" && m.saved);
  const tick = (1 - low) * 0.07;
  const single = series.filter((s) => !s.saved).length === 1;
  const ref = usePlot((width) => {
    const marks: Plot.Markish[] = [];
    if (band) marks.push(Plot.rect([band], { x1: "x1", x2: "x2", y1: low, y2: 1, fill: COLORS.chrome }),
      Plot.ruleX([band.x1, band.x2], { stroke: COLORS.trace, strokeOpacity: 0.4 }));
    for (const s of [...series].sort((a, b) => Number(!!b.saved) - Number(!!a.saved))) {
      const pts = s.points.filter((p) => p.x <= domain[1] * 1.0001);
      marks.push(Plot.lineY(pts, { x: "x", y: "recall", curve: "step-after", stroke: COLORS.trace, strokeWidth: s.saved ? 1.75 : single ? 2.25 : 2,
        strokeOpacity: s.saved ? 0.5 : 1, strokeDasharray: s.saved ? "6 4" : s.dash || undefined }));
    }
    marks.push(Plot.dot(savedDots, {
      x: "x", y: "recall", symbol: (d: Marker) => plotSymbol(STYLE[d.method].shape), fill: COLORS.chrome,
      stroke: (d: Marker) => STYLE[d.method].color, strokeOpacity: 0.8, strokeWidth: 1.75,
      r: (d: Marker) => (d.method === "budget_beam" ? 7.5 : 6),
      title: (d: Marker) => `Saved run · ${STYLE[d.method].label}: ${xFormat(d.x)}, recall ${d.recall.toFixed(1)}`,
    }));
    if (checkpoints) marks.push(Plot.dot(checkpoints.filter((c) => c.x <= domain[1]), { x: "x", y: "recall", r: 3, fill: COLORS.chrome, stroke: COLORS.muted, strokeWidth: 1.3 }));
    marks.push(Plot.ruleX(oracles, { x: "x", y1: (d: Marker) => d.recall - tick, y2: (d: Marker) => d.recall + tick, stroke: COLORS.ink, strokeWidth: 2, strokeDasharray: "4 3" }));
    marks.push(Plot.dot(dots, {
      x: "x", y: "recall", symbol: (d: Marker) => plotSymbol(STYLE[d.method].shape),
      fill: (d: Marker) => (STYLE[d.method].hollow ? COLORS.chrome : STYLE[d.method].color),
      stroke: (d: Marker) => (STYLE[d.method].hollow ? STYLE[d.method].color : COLORS.chrome),
      strokeWidth: (d: Marker) => (STYLE[d.method].hollow ? 2.2 : 1.5),
      r: (d: Marker) => (d.method === "budget_beam" ? (single ? 9.5 : 7.5) : single ? 7.5 : 6),
      title: (d: Marker) => `${STYLE[d.method].label}: ${xFormat(d.x)}, recall ${d.recall.toFixed(1)}${d.method === "fixed_matched" ? ". " + MATCH_NOTE : ""}`,
    }));
    if (!single) marks.push(Plot.text(dots.filter((d) => d.method === "budget_beam" && d.key), {
      x: "x", y: "recall", text: "key", dy: -15, fill: COLORS.bb, fontWeight: 600, fontFamily: '"IBM Plex Mono", monospace',
      stroke: COLORS.chrome, strokeWidth: 4, paintOrder: "stroke",
    }));
    const chart = Plot.plot({
      width, height, marginLeft: MARGIN.left, marginRight: MARGIN.right, marginTop: 16, marginBottom: 46, style: FONT,
      x: { type: "log", domain, ticks: logTicks(domain), tickFormat: xFormat, label: xLabel, labelAnchor: "center", labelArrow: "none", labelOffset: 40 },
      y: { domain: [low, 1], ticks: yTicks, tickFormat: ".1f", grid: true, label: `tie-aware recall@${k}`, labelAnchor: "center", labelArrow: "none", labelOffset: 48 },
      r: { type: "identity" },
      marks,
    });
    chart.insertAdjacentHTML("afterbegin", HATCH);
    chart.querySelector('g[aria-label="rect"] rect')?.setAttribute("fill", `url(#${band?.loss ? "hatch-loss" : "hatch-saved"})`);
    return chart;
  }, [series, markers, checkpoints, band, domain, xLabel, k, height]);
  return (
    <div ref={ref} className="plot w-full" style={{ height }} data-testid={testId} data-lines={series.length} data-axis={axis}
      data-markers={dots.map((d) => (single ? d.method : `${d.method}-${d.series}`)).concat(oracles.map((o) => (single ? "oracle" : `oracle-${o.series}`))).join(",")}
      data-saved-markers={savedDots.map((d) => d.method).join(",")}
      data-band={band ? (band.loss ? "loss" : "saved") : ""} role="img" aria-label={`Search path: recall against ${xLabel}`} />
  );
}
