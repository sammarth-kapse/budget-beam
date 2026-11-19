import { scaleLog } from "d3-scale";
import type { Doc, Query } from "./types";
import { COLORS, int, matchedShown, outOfRange } from "./data";

const M = { top: 16, right: 20, bottom: 52, left: 76 };

function Cross({ x, y }: { x: number; y: number }) {
  const r = 4.5;
  return (
    <path d={`M${x - r},${y - r}L${x + r},${y + r}M${x - r},${y + r}L${x + r},${y - r}`}
      stroke={COLORS.ink} strokeWidth={1.6} strokeOpacity={0.8} data-loss="1" />
  );
}

export function Scatter({ doc, query, target, width, height }: {
  doc: Doc; query: Query; target: string; width: number; height: number;
}) {
  const t = doc.targets[target];
  const w = width - M.left - M.right;
  const h = height - M.top - M.bottom;
  if (!matchedShown(t) || outOfRange(t, "budget_beam").out) {
    const why = outOfRange(t, "budget_beam").out
      ? `Budget Beam is out of range at this target (max ${outOfRange(t, "budget_beam").max.toFixed(4)} on half A)`
      : `no list size reaches Budget Beam's recall (max ${t.fixed_matched.max_recall_mean.toFixed(4)})`;
    return (
      <svg width={width} height={height} data-testid="scatter">
        <text x={width / 2} y={height / 2} textAnchor="middle" className="note">{why}: no scatter</text>
      </svg>
    );
  }
  const pts = doc.queries.map((q) => ({
    q, fx: q.rules[target].fixed_matched!.dist, bx: q.rules[target].budget_beam!.dist,
    loss: q.rules[target].budget_beam!.loss_vs_matched === true,
  }));
  const all = pts.flatMap((p) => [p.fx, p.bx]);
  const lo = Math.min(...all) / 1.15;
  const hi = Math.max(...all) * 1.15;
  const x = scaleLog().domain([lo, hi]).range([0, w]);
  const y = scaleLog().domain([lo, hi]).range([h, 0]);
  const ticks = x.ticks(5).filter((v) => [1, 2, 5].includes(Number(String(v)[0])));
  const me = pts.find((p) => p.q.position === query.position)!;

  return (
    <svg width={width} height={height} data-testid="scatter" role="img"
      aria-label="Every exported query: matched fixed ef's distances against Budget Beam's">
      <g transform={`translate(${M.left},${M.top})`}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={0} y2={h} stroke={COLORS.grid} />
            <line x1={0} x2={w} y1={y(v)} y2={y(v)} stroke={COLORS.grid} />
            <text x={x(v)} y={h + 20} textAnchor="middle" className="tick">{int(v)}</text>
            <text x={-10} y={y(v)} dy="0.32em" textAnchor="end" className="tick">{int(v)}</text>
          </g>
        ))}
        <line x1={x(lo)} y1={y(lo)} x2={x(hi)} y2={y(hi)} stroke={COLORS.ink} strokeOpacity={0.55}
          strokeDasharray="6 4" data-testid="diagonal" />
        <text x={x(hi) - 6} y={y(hi) + 16} textAnchor="end" className="note">equal distances</text>
        <text x={w - 6} y={h - 10} textAnchor="end" className="note">below: Budget Beam computes fewer</text>
        {pts.filter((p) => !p.loss).map((p) => (
          <circle key={p.q.position} cx={x(p.fx)} cy={y(p.bx)} r={3.4} fill={COLORS.ink} fillOpacity={0.3} />
        ))}
        {pts.filter((p) => p.loss).map((p) => <Cross key={p.q.position} x={x(p.fx)} y={y(p.bx)} />)}
        <circle cx={x(me.fx)} cy={y(me.bx)} r={11} fill="none" stroke={COLORS.bb} strokeWidth={2.75}
          data-testid="scatter-current" />
        <text x={w / 2} y={h + 42} textAnchor="middle" className="axis-title">
          matched fixed ef (L = {t.fixed_matched.list_size}): distances per query (log)
        </text>
        <text transform={`translate(${-60},${h / 2}) rotate(-90)`} textAnchor="middle" className="axis-title">
          Budget Beam: distances per query (log)
        </text>
      </g>
    </svg>
  );
}
