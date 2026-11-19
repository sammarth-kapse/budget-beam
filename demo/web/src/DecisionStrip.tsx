import { scaleLog } from "d3-scale";
import type { Doc, Query } from "./types";
import { COLORS, outOfRange, priceText } from "./data";
import { logTicks, MARGIN, xDomainOf } from "./PathChart";

/** Budget Beam's decision at each checkpoint: the C++ policy's best predicted gain per
 * distance (exported as `best`) against the price, and the exported decision codes. */
export function DecisionStrip({ doc, query, target, width, height }: {
  doc: Doc; query: Query; target: string; width: number; height: number;
}) {
  const top = 22;
  const bottom = 46;
  const w = width - MARGIN.left - MARGIN.right;
  const h = height - top - bottom;
  const domain = xDomainOf(doc, query);
  const x = scaleLog().domain(domain).range([0, w]);
  const t = doc.targets[target];
  const price = t.price;
  const codes = query.decisions[target];
  const bbOut = outOfRange(t, "budget_beam").out;
  const cp = query.checkpoints;
  const shown = cp.dist.map((dist, i) => ({ i, dist, best: cp.best[i], code: codes[i] }))
    .filter((c) => c.dist <= domain[1]);
  const hidden = cp.dist.length - shown.length;
  const positive = shown.map((c) => c.best ?? 0).filter((v) => v > 0);
  const hi = Math.max(price, ...positive) * 2;
  const lo = Math.min(price, ...positive) / 3;
  const y = scaleLog().domain([lo, hi]).range([h, 0]).clamp(true);
  const firstStop = codes.indexOf("0");
  const stopIndex = firstStop >= 0 ? firstStop : cp.dist.length - 1;
  let gap = Infinity;
  for (let j = 1; j < shown.length; j++) gap = Math.min(gap, x(shown[j].dist) - x(shown[j - 1].dist));
  const barW = Math.max(3, Math.min(12, gap * 0.6));

  return (
    <svg width={width} height={height} data-testid="decision-strip" role="img"
      aria-label="Budget Beam's predicted gain per distance at each checkpoint against its price">
      <g transform={`translate(${MARGIN.left},${top})`}>
        <line x1={0} x2={w} y1={h} y2={h} stroke={COLORS.grid} />
        {shown.map((c) => {
          const after = c.i > stopIndex;
          const isStop = c.i === stopIndex && !bbOut;
          const v = c.best;
          const cx = x(c.dist);
          if (v === null) {
            return (
              <g key={c.i} opacity={after ? 0.22 : 1}>
                <text x={cx} y={h - 6} textAnchor="middle" className="tick">–</text>
              </g>
            );
          }
          const yTop = v > 0 ? y(v) : h - 2;
          return (
            <g key={c.i} opacity={after ? 0.22 : 1} data-testid={isStop ? "strip-stop" : undefined}
              data-after={after ? "1" : "0"}>
              <rect x={cx - barW / 2} y={yTop} width={barW} height={Math.max(h - yTop, 2)} rx={2}
                fill={isStop ? COLORS.bb : COLORS.ink} fillOpacity={isStop ? 1 : 0.72} />
              {isStop && (
                <text x={cx} y={-8} textAnchor="middle" className="strip-stop">stop</text>
              )}
            </g>
          );
        })}
        {!bbOut && (
          <g data-testid="price-line">
            <line x1={0} x2={w} y1={y(price)} y2={y(price)} stroke={COLORS.bb} strokeWidth={2}
              strokeDasharray="7 4" />
            <text x={w + 10} y={y(price)} dy="0.32em" className="note">price λ {priceText(price)}</text>
          </g>
        )}
        {bbOut && (
          <text x={0} y={-8} className="note">
            Budget Beam is out of range at this target: no price or stop drawn
          </text>
        )}
        {logTicks(x).map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={h} y2={h + 5} stroke={COLORS.muted} />
            <text x={x(v)} y={h + 20} textAnchor="middle" className="tick">{v.toLocaleString("en-US")}</text>
          </g>
        ))}
        <text x={w / 2} y={h + 42} textAnchor="middle" className="axis-title">distances computed (log scale)</text>
        {hidden > 0 && <text x={w + 10} y={h} className="note">+{hidden} beyond</text>}
      </g>
    </svg>
  );
}
