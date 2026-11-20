import * as Plot from "@observablehq/plot";
import { Swatch } from "@/components/Glyph";
import { Card, CardHeader } from "@/components/ui/card";
import { COLORS, int, STYLE } from "@/lib/data";
import type { GroupId, GroupTarget, Method } from "@/lib/types";
import { FONT, usePlot } from "./usePlot";

export function GroupCharts({ block, id, k, time }: {block: GroupTarget; id: GroupId; k: number; time: boolean}) {
  const group = block.groups[id];
  if (group.status !== "available" || !group.means) return null;
  const means = group.means;
  const ratios = group.vs_fixed_matched;
  const rows = block.methods.map(method => ({
    method, label: STYLE[method].label, ...means[method],
    ratio: ratios && !("status" in ratios) ? ratios[method] : undefined,
    range: block.in_range[method] ? "" : " · out of range",
  }));
  const bbRatio = rows.find(r => r.method === "budget_beam")?.ratio;
  const scope = `${group.label} · ${int(group.count!)} queries`;
  return <div className="grid gap-4">
    {time && <p className="px-6 text-sm text-muted">Group timing is unavailable. Both charts show counted distances.</p>}
    <div className="grid items-start gap-4 xl:grid-cols-2">
      <Card data-testid="group-means"><CardHeader title="Achieved recall and search work" description={scope} />
        <div className="flex flex-wrap gap-x-4 gap-y-1 px-6 pt-3 text-sm">
          {(["budget_beam", "fixed_matched"] as const).filter(m => block.methods.includes(m)).map(m =>
            <span className="inline-flex items-center gap-1" key={m}>
              <Swatch {...STYLE[m]} />{STYLE[m].label}{!block.in_range[m] && " · out of range"}
            </span>)}
        </div>
        <MeansPlot rows={rows} k={k} />
        <details className="px-6 pb-4 text-sm"><summary>Mean values by method</summary>
          <div className="overflow-x-auto"><table className="data-table mt-2"><thead><tr><th>Method</th><th>Recall@{k}</th><th>Distances</th></tr></thead>
            <tbody>{rows.map(r => <tr key={r.method}><th scope="row">{r.label}{r.range}</th><td className="num">{r.recall_mean.toFixed(4)}</td><td className="num">{r.dist_mean.toFixed(1)}</td></tr>)}</tbody>
          </table></div>
        </details>
      </Card>
      <Card data-testid="group-ratios"><CardHeader title={`Distances relative to matched fixed ef · ${group.label}`}
        description={`${int(group.count!)} queries · distance computations, counted${block.matched.status === "available" ? ` · matched fixed ef (L = ${block.matched.list_size})` : ""}`} />
        {ratios && !("status" in ratios) ? <>
          <RatioPlot rows={rows} />
          {bbRatio?.reference_recall_mean != null && bbRatio.method_recall_mean != null && <p className="px-6 pb-1 text-sm">
            Mean recall@{k} · Budget Beam {bbRatio.method_recall_mean.toFixed(4)} · matched fixed ef {bbRatio.reference_recall_mean.toFixed(4)}
          </p>}
          <p className="px-6 text-sm text-muted">Above 1× means fewer distances. Bars show paired 95% intervals when the group has at least 20 queries.</p>
          <details className="px-6 py-4 text-sm"><summary>Ratios and achieved recall</summary><div className="overflow-x-auto">
            <table className="data-table mt-2"><thead><tr><th>Method</th><th>Ratio</th><th>95% interval</th><th>Method recall</th><th>Fixed recall</th></tr></thead>
              <tbody>{rows.map(({method, label, ratio, range}) => ratio && <tr key={method}><th scope="row">{label}{range}</th><td className="num">{ratio.estimate.toFixed(3)}×</td><td className="num">{ratio.low != null && ratio.high != null ? `${ratio.low.toFixed(3)}–${ratio.high.toFixed(3)}` : ratio.status === "reference" ? "Reference" : "Unavailable"}</td>
                <td className="num">{(ratio.method_recall_mean ?? means[method].recall_mean).toFixed(4)}</td><td className="num">{means.fixed_matched.recall_mean.toFixed(4)}</td></tr>)}</tbody>
            </table></div>
          </details>
        </> : <p className="p-6 text-muted">{block.matched.reason}</p>}
      </Card>
    </div>
    <p className="px-6 text-sm text-muted">Fixed ef is matched across all held-out queries. Recall can differ inside a group. Ratios for groups selected by their outcomes describe those queries.</p>
  </div>;
}

function symbol(method: Method): Plot.SymbolName {
  const shape = STYLE[method].shape;
  return shape === "tick" ? "cross" : shape;
}

type Point = {method: Method; label: string; range: string; dist_mean: number; recall_mean: number};
function MeansPlot({rows, k}: {rows: Point[]; k: number}) {
  const ref = usePlot(width => Plot.plot({
    width, height: 328, style: FONT, marginLeft: 66, marginBottom: 48,
    x: {label: "Mean distances per query", grid: true, ticks: 5},
    y: {label: `Mean recall@${k}`, grid: true},
    marks: rows.map(r => Plot.dot([r], {x: "dist_mean", y: "recall_mean", r: 6,
      symbol: symbol(r.method),
      stroke: STYLE[r.method].color, fill: STYLE[r.method].hollow ? "none" : STYLE[r.method].color,
      title: () => `${r.label}${r.range}\n${r.dist_mean.toFixed(1)} distances · recall ${r.recall_mean.toFixed(4)}`}))
  }), [rows, k]);
  return <div ref={ref} className="plot mx-3 my-3 bg-chrome" />;
}

type RatioPoint = Point & {ratio?: {estimate: number; low?: number | null; high?: number | null}};
function RatioPlot({rows}: {rows: RatioPoint[]}) {
  const ref = usePlot(width => {
    const points = rows.flatMap(r => r.ratio ? [{...r, ...r.ratio, name: r.label + r.range + (r.method === "oracle" ? " · bound" : "")}] : []);
    return Plot.plot({width, height: 55 + points.length * 28, style: FONT,
      marginLeft: Math.min(280, Math.max(...points.map(p => p.name.length)) * 7 + 12), marginRight: 20, marginBottom: 40,
      y: {domain: points.map(r => r.name), label: null, tickSize: 0},
      x: {label: "Matched fixed ef / method", ticks: 4, grid: true},
      marks: [Plot.ruleX([1], {stroke: COLORS.muted}), ...points.flatMap(r => [
        r.low != null && r.high != null ? Plot.ruleY([r], {y: "name", x1: "low", x2: "high", stroke: STYLE[r.method].color, strokeWidth: 2}) : null,
        Plot.dot([r], {x: "estimate", y: "name", symbol: symbol(r.method), stroke: STYLE[r.method].color, fill: STYLE[r.method].hollow ? COLORS.chrome : STYLE[r.method].color, r: 5, title: () => `${r.name} · ${r.estimate.toFixed(3)}×`})
      ])]});
  }, [rows]);
  return <div className="mx-3 my-3 overflow-x-auto"><div ref={ref} className="plot min-w-[380px] bg-chrome" /></div>;
}
