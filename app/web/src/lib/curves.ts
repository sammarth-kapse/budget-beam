// Overview's Budget Beam speedups and chart sentence. The values come from the
// recorded curves in /api/overview.
import type { Ratio } from "./types";
import { targetLabel } from "./data";

export type PointStatus = "recorded" | "out of range" | "no record";
export interface CurvePoint { target: number; status: PointStatus; value: Ratio }
export interface CurveSeries {
  id: string; label: string; short: string; color: string; points: CurvePoint[];
}

const plotted = (points: CurvePoint[]) => points.filter((p): p is CurvePoint & {value: NonNullable<Ratio>} => p.status === "recorded" && !!p.value);
const at = (p: {target: number}) => targetLabel(p.target);

const NUMBER = ["", "one", "two", "three", "four", "five"];
const list = (items: string[]) => items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} or ${items[items.length - 1]}`;

/** One sentence for the in-RAM graphs' time curves (3c): where all of them grow, peak and fall. */
export function graphsSentence(series: CurveSeries[], targets: number[]): string | null {
  const graphs = series.map(s => ({s, pts: plotted(s.points)})).filter(g => g.pts.length > 1);
  if (!graphs.length || graphs.length !== series.length) return null;
  const increasing = (pts: ReturnType<typeof plotted>, upTo: number) => {
    const part = pts.filter(p => p.target <= upTo);
    return part.length > 1 && part.every((p, i) => i === 0 || p.value[0] > part[i - 1].value[0]);
  };
  const grows = [...targets].reverse().find(t => graphs.every(g => increasing(g.pts, t)));
  const parts: string[] = [];
  if (grows !== undefined) {
    const start = Math.min(...graphs.map(g => g.pts[0].target));
    const late = graphs.filter(g => g.pts[0].target !== start);
    const note = late.length ? ` (${late.map(g => {
      const missing = g.s.points.filter(p => p.target < g.pts[0].target).map(p => `${p.status} at ${at(p)}`);
      return `from ${at(g.pts[0])} on ${g.s.short}${missing.length ? `, ${missing.join(", ")}` : ""}`;
    }).join("; ")})` : "";
    parts.push(`grows from ${targetLabel(start)} to ${targetLabel(grows)}${note}`);
  }
  const peaks = [...new Set(graphs.map(g => {
    const v = g.pts.map(p => p.value[0]);
    return g.pts[v.indexOf(Math.max(...v))].target;
  }))].sort((a, b) => a - b);
  parts.push(`peaks at ${list(peaks.map(targetLabel))}`);
  const lastTarget = targets[targets.length - 1];
  const falls = graphs.every(g => {
    const n = g.pts.length;
    return g.pts[n - 1].target === lastTarget && g.pts[n - 1].value[0] < g.pts[n - 2].value[0];
  });
  const count = NUMBER[graphs.length] ?? String(graphs.length);
  return `On all ${count} in-RAM graphs the speedup ${parts.join(" and ")}${falls ? `; at ${targetLabel(lastTarget)} it falls` : ""}.`;
}
