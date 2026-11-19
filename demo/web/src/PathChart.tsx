import { scaleLinear, scaleLog, type ScaleLogarithmic } from "d3-scale";
import { curveStepAfter, line } from "d3-shape";
import type { Doc, Query, Stop } from "./types";
import { COLORS, pathOf, stopsOf, TARGET_KEYS, type PathPoint } from "./data";

export const MARGIN = { top: 46, right: 132, bottom: 34, left: 72 };

/** Log-scale ticks with leading digit 1, 2 or 5. */
export function logTicks(x: ScaleLogarithmic<number, number>): number[] {
  return x.ticks(12).filter((v) => [1, 2, 5].includes(Number(String(v)[0])));
}

/** One x domain per query, shared by every target, so only the markers move. Log scale:
 * stops from 0.90 to 0.99 differ several-fold in distances. */
export function xDomainOf(doc: Doc, query: Query): [number, number] {
  let most = 0;
  for (const key of TARGET_KEYS) {
    const s = stopsOf(doc, query, key);
    for (const stop of [s.fixed, s.bb, s.oneShot, s.oracle]) if (stop) most = Math.max(most, stop.dist);
  }
  const path = pathOf(query, doc.meta.k);
  const end = path[path.length - 1].dist;
  return [path[0].dist * 0.92, Math.min(end, Math.max(most * 1.25, path[0].dist * 3))];
}

export function Marker({ x, y, shape, color, testId }: {
  x: number; y: number; shape: "circle" | "diamond" | "triangle"; color: string; testId: string;
}) {
  const style = { transform: `translate(${x}px, ${y}px)`, transition: "transform 150ms ease-out" };
  const ring = { stroke: COLORS.bg, strokeWidth: 2.5 };
  return (
    <g data-testid={testId} data-x={x.toFixed(1)} style={style}>
      {shape === "circle" && <circle r={9} fill={color} {...ring} />}
      {shape === "diamond" && <rect x={-8} y={-8} width={16} height={16} fill={color}
        transform="rotate(45)" {...ring} />}
      {shape === "triangle" && <path d="M0,-10 L9,6 L-9,6 Z" fill={color} {...ring} />}
    </g>
  );
}

function Band({ x, fixed, bb, height }: {
  x: ScaleLogarithmic<number, number>; fixed: Stop; bb: Stop; height: number;
}) {
  const loss = bb.loss_vs_matched === true;
  const left = x(Math.min(fixed.dist, bb.dist));
  const right = x(Math.max(fixed.dist, bb.dist));
  const parts: string[] = [];
  if (bb.dist <= fixed.dist) parts.push(`saved ${Math.round((100 * (fixed.dist - bb.dist)) / fixed.dist)}% of distances`);
  else parts.push(`extra ${Math.round((100 * (bb.dist - fixed.dist)) / fixed.dist)}% distances`);
  if (bb.recall < fixed.recall) parts.push(`recall lost ${(fixed.recall - bb.recall).toFixed(1)}`);
  const centre = Math.min(Math.max((left + right) / 2, 150), x.range()[1] - 150);
  return (
    <g data-testid="band" data-style={loss ? "loss" : "saved"}>
      <rect x={left} y={0} width={Math.max(right - left, 1)} height={height}
        fill={`url(#${loss ? "hatch-loss" : "hatch-saved"})`} />
      <line x1={left} x2={left} y1={0} y2={height} stroke={COLORS.ink} strokeOpacity={0.35} />
      <line x1={right} x2={right} y1={0} y2={height} stroke={COLORS.ink} strokeOpacity={0.35} />
      <g transform={`translate(${centre}, -14)`}>
        <text className={loss ? "band-label loss" : "band-label"} textAnchor="middle" fill={COLORS.ink}>
          {loss && <tspan fontWeight={700}>LOSS: </tspan>}{parts.join(" · ")}
        </text>
      </g>
    </g>
  );
}

export function PathChart({ doc, query, target, showOneShot, width, height }: {
  doc: Doc; query: Query; target: string; showOneShot: boolean; width: number; height: number;
}) {
  const k = doc.meta.k;
  const w = width - MARGIN.left - MARGIN.right;
  const h = height - MARGIN.top - MARGIN.bottom;
  const domain = xDomainOf(doc, query);
  const x = scaleLog().domain(domain).range([0, w]);
  const path = pathOf(query, k).filter((p) => p.dist <= domain[1]);
  const low = Math.min(0.5, Math.max(0, Math.floor(Math.min(...path.map((p) => p.recall)) * 10 - 1) / 10));
  const y = scaleLinear().domain([low, 1]).range([h, 0]);
  const d = line<PathPoint>().x((p) => x(p.dist)).y((p) => y(p.recall)).curve(curveStepAfter)(path) ?? "";
  const s = stopsOf(doc, query, target);
  const cp = query.checkpoints;
  const yTicks: number[] = [];
  for (let v = low; v <= 1.0001; v += 0.1) yTicks.push(Math.round(v * 10) / 10);
  const at = (stop: Stop) => [x(stop.dist), y(stop.recall)] as const;
  const markerKey = `${doc.meta.experiment}-${query.position}`;

  return (
    <svg width={width} height={height} data-testid="path-chart" role="img"
      aria-label="Search path of the shown query: recall against distances">
      <defs>
        <pattern id="hatch-saved" width={9} height={9} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width={9} height={9} fill={COLORS.bg} />
          <line x1={0} y1={0} x2={0} y2={9} stroke={COLORS.muted} strokeWidth={1.5} strokeOpacity={0.35} />
        </pattern>
        <pattern id="hatch-loss" width={8} height={8} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width={8} height={8} fill={COLORS.bg} />
          <line x1={0} y1={0} x2={0} y2={8} stroke={COLORS.ink} strokeWidth={1.5} strokeOpacity={0.5} />
          <line x1={0} y1={0} x2={8} y2={0} stroke={COLORS.ink} strokeWidth={1.5} strokeOpacity={0.5} />
        </pattern>
      </defs>
      <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={0} x2={w} y1={y(v)} y2={y(v)} stroke={COLORS.grid} />
            <text x={-12} y={y(v)} dy="0.32em" textAnchor="end" className="tick">{v.toFixed(1)}</text>
          </g>
        ))}
        {logTicks(x).map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={h} y2={h + 5} stroke={COLORS.muted} />
            <text x={x(v)} y={h + 22} textAnchor="middle" className="tick">{v.toLocaleString("en-US")}</text>
          </g>
        ))}
        <text transform={`translate(${-54},${h / 2}) rotate(-90)`} textAnchor="middle" className="axis-title">
          tie-aware recall@{k}
        </text>
        {s.fixed && s.bb && <Band x={x} fixed={s.fixed} bb={s.bb} height={h} />}
        <path d={d} fill="none" stroke={COLORS.ink} strokeWidth={2.25} data-testid="path-line" />
        {cp.dist.map((dist, i) => dist <= domain[1] && (
          <circle key={i} cx={x(dist)} cy={y(cp.hits[i] / k)} r={3.2} fill={COLORS.bg}
            stroke={COLORS.muted} strokeWidth={1.4} />
        ))}
        <g key={markerKey}>
          <g data-testid="oracle-tick" style={{ transform: `translate(${at(s.oracle)[0]}px, ${at(s.oracle)[1]}px)`, transition: "transform 150ms ease-out" }}>
            <line y1={-30} y2={30} stroke={COLORS.ink} strokeWidth={1.5} strokeDasharray="4 3" />
          </g>
          {s.fixed && <Marker x={at(s.fixed)[0]} y={at(s.fixed)[1]} shape="circle" color={COLORS.fixed} testId="marker-fixed" />}
          {showOneShot && s.oneShot && <Marker x={at(s.oneShot)[0]} y={at(s.oneShot)[1]} shape="triangle" color={COLORS.oneShot} testId="marker-oneshot" />}
          {s.bb && <Marker x={at(s.bb)[0]} y={at(s.bb)[1]} shape="diamond" color={COLORS.bb} testId="marker-bb" />}
        </g>
        {path[path.length - 1].list < doc.meta.grid[doc.meta.grid.length - 1] && (
          <text x={w + 10} y={y(path[path.length - 1].recall)} dy="0.32em" className="note">
            → L = {doc.meta.grid[doc.meta.grid.length - 1]}
          </text>
        )}
      </g>
    </svg>
  );
}
