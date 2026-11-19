import { scaleLog } from "d3-scale";
import type { Doc, Query } from "./types";
import { COLORS, outOfRange, priceText } from "./data";
import { MARGIN, xDomainOf } from "./PathChart";

/** Budget Beam's decision at each checkpoint: the C++ policy's best predicted gain per
 * distance (exported as `best`) against the price, and the exported decision codes. Same
 * x axis as the path chart above it. */
export function DecisionStrip({ doc, query, target, width, height }: {
  doc: Doc; query: Query; target: string; width: number; height: number;
}) {
  const top = 30;
  const bottom = 24;
  const w = width - MARGIN.left - MARGIN.right;
  const h = height - top - bottom;
  const domain = xDomainOf(doc, [query]);
  const x = scaleLog().domain(domain).range([0, w]);
  const t = doc.targets[target];
  const price = t.price;
  const codes = query.decisions[target];
  const bbOut = outOfRange(t.knobs.budget_beam);
  const cp = query.checkpoints;
  const shown = cp.dist.map((dist, i) => ({ i, dist, best: cp.best[i] })).filter((c) => c.dist <= domain[1]);
  const positive = shown.map((c) => c.best ?? 0).filter((v) => v > 0);
  const hi = Math.max(price, ...positive) * 2;
  const lo = Math.min(price, ...positive) / 3;
  const y = scaleLog().domain([lo, hi]).range([h, 0]).clamp(true);
  const firstStop = codes.indexOf("0");
  const stopIndex = firstStop >= 0 ? firstStop : cp.dist.length - 1;
  let gap = Infinity;
  for (let j = 1; j < shown.length; j++) gap = Math.min(gap, x(shown[j].dist) - x(shown[j - 1].dist));
  const barW = Math.max(4, Math.min(14, gap * 0.6));

  return (
    <svg width={width} height={height} data-testid="decision-strip" role="img"
      aria-label="Budget Beam's predicted gain per distance at each checkpoint against its price">
      <g transform={`translate(${MARGIN.left},${top})`}>
        {!bbOut && <text x={0} y={-12} className="tick">Budget Beam at each checkpoint: predicted gain per distance (bars) against its price λ (dashed); it stops at the first bar below</text>}
        <line x1={0} x2={w} y1={h} y2={h} stroke={COLORS.grid} />
        {shown.map((c) => {
          const after = c.i > stopIndex;
          const isStop = c.i === stopIndex && !bbOut;
          const cx = x(c.dist);
          if (c.best === null) return null;  // the last checkpoint: the policy is not asked
          const yTop = c.best > 0 ? y(c.best) : h - 2;
          return (
            <g key={c.i} opacity={after ? 0.25 : 1} data-testid={isStop ? "strip-stop" : undefined}>
              <rect x={cx - barW / 2} y={yTop} width={barW} height={Math.max(h - yTop, 2)} rx={2}
                fill={isStop ? COLORS.bb : COLORS.ink} fillOpacity={isStop ? 1 : 0.7} />
              {isStop && <text x={cx} y={h + 18} textAnchor="middle" className="strip-stop">stop</text>}
            </g>
          );
        })}
        {!bbOut ? (
          <g data-testid="price-line">
            <line x1={0} x2={w} y1={y(price)} y2={y(price)} stroke={COLORS.bb} strokeWidth={2} strokeDasharray="7 4" />
            <text x={w + 10} y={y(price)} dy="0.32em" className="tick">λ {priceText(price)}</text>
          </g>
        ) : (
          <text x={0} y={-12} className="tick">Budget Beam is out of range at this target (its half-A price misses it): no price or stop drawn</text>
        )}
      </g>
    </svg>
  );
}
