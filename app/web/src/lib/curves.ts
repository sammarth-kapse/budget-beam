// Budget Beam's recorded speedup at each recall target, and the sentence under each of the
// two curve charts. Every value comes from a record (the export's recorded Budget Beam row, or
// /api/overview's `curves`); the sentences only quote plotted values and only state a
// trend every plotted value shows.
import type { Doc, Ratio } from "./types";
import { TARGET_KEYS, targetLabel, times } from "./data";

export type PointStatus = "recorded" | "out of range" | "no record";
export interface CurvePoint { target: number; status: PointStatus; value: Ratio }
export interface CurveSeries {
  id: string; label: string; short: string; color: string; dashed?: boolean; points: CurvePoint[];
}

/** The export's recorded Budget Beam row at every target, one measure. */
export function exportCurve(doc: Doc, measure: "time" | "dist"): CurvePoint[] {
  return TARGET_KEYS.map(key => {
    const row = doc.targets[key]?.recorded.rows.find(r => r.method === "budget_beam");
    const m = row?.[measure];
    const target = Number(key);
    if (!row || !m) return {target, status: "no record", value: null};
    if (!m.in_range) return {target, status: "out of range", value: null};
    return {target, status: m.ratio ? "recorded" : "no record", value: m.ratio};
  });
}

const plotted = (points: CurvePoint[]) => points.filter((p): p is CurvePoint & {value: NonNullable<Ratio>} => p.status === "recorded" && !!p.value);
const at = (p: {target: number}) => targetLabel(p.target);

/** One trend sentence for the measure shown (2c, UI-3b): rise, peak and fall, or lowest
 * and highest when the plotted values move both ways. `measure`: "time" or "distances". */
export function savingSentence(points: CurvePoint[], measure: string): string | null {
  const pts = plotted(points);
  if (!pts.length) return null;
  const v = pts.map(p => p.value[0]);
  const saving = `Budget Beam's saving in ${measure}`;
  if (pts.length === 1) return `Only ${at(pts[0])} is in range: ${saving} there is ${times(v[0])}.`;
  const peak = v.indexOf(Math.max(...v));
  const last = pts.length - 1;
  const rises = v.slice(0, peak + 1).every((x, i, a) => i === 0 || x > a[i - 1]);
  const falls = v.slice(peak).every((x, i, a) => i === 0 || x < a[i - 1]);
  const first = `${times(v[0])} at ${at(pts[0])}`;
  if (rises && peak === last) return `${saving} rises from ${first} to ${times(v[last])} at ${at(pts[last])}.`;
  if (rises && falls && peak > 0) return `${saving} rises from ${first} to a peak of ${times(v[peak])} at ${at(pts[peak])}, then falls to ${times(v[last])} at ${at(pts[last])}.`;
  if (falls && peak === 0) return `${saving} falls from ${first} to ${times(v[last])} at ${at(pts[last])}.`;
  const low = v.indexOf(Math.min(...v));
  return `${saving} is lowest at ${at(pts[low])}, ${times(v[low])}, and highest at ${at(pts[peak])}, ${times(v[peak])}.`;
}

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
