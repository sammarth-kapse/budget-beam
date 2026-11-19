import { scaleLinear, scaleLog, type ScaleLogarithmic } from "d3-scale";
import { curveStepAfter, line } from "d3-shape";
import type { Doc, Method, Query, Stop } from "./types";
import { METHODS } from "./types";
import { COLORS, pathOf, stopOf, STYLE, TARGET_KEYS, type PathPoint } from "./data";
import { Glyph } from "./Mark";

export const MARGIN = { top: 40, right: 124, bottom: 60, left: 76 };

export interface Shown { name: string; label: string; key: string; query: Query; dash: string }

/** Log ticks with leading digit 1, 2 or 5. */
export function logTicks(x: ScaleLogarithmic<number, number>): number[] {
  const t = x.ticks(10).filter((v) => [1, 2, 5].includes(Number(String(v)[0])));
  return t.length > 9 ? t.filter((v) => Number(String(v)[0]) !== 2) : t;
}

/** One x domain for the shown queries over every target and method, so a target change
 * moves only the markers. */
export function xDomainOf(doc: Doc, queries: Query[]): [number, number] {
  let lo = Infinity, hi = 0, end = 0;
  for (const q of queries) {
    const path = pathOf(q, doc.meta.k);
    lo = Math.min(lo, path[0].dist);
    end = Math.max(end, path[path.length - 1].dist);
    for (const key of TARGET_KEYS) for (const m of METHODS) {
      const s = stopOf(doc, q, key, m).stop;
      if (s) hi = Math.max(hi, s.dist);
    }
  }
  return [lo * 0.9, Math.min(end, Math.max(hi * 1.15, lo * 3))];
}

function Band({ x, fixed, bb, height }: { x: ScaleLogarithmic<number, number>; fixed: Stop; bb: Stop; height: number }) {
  const loss = bb.dist > fixed.dist || bb.recall < fixed.recall;
  const left = x(Math.min(fixed.dist, bb.dist));
  const right = x(Math.max(fixed.dist, bb.dist));
  const parts: string[] = [];
  if (bb.dist <= fixed.dist) parts.push(`saved ${Math.round((100 * (fixed.dist - bb.dist)) / fixed.dist)}% of distances`);
  else parts.push(`${Math.round((100 * (bb.dist - fixed.dist)) / fixed.dist)}% more distances`);
  if (bb.recall < fixed.recall) parts.push(`recall ${(fixed.recall - bb.recall).toFixed(1)} lower`);
  if (bb.recall > fixed.recall) parts.push(`recall ${(bb.recall - fixed.recall).toFixed(1)} higher`);
  const centre = Math.min(Math.max((left + right) / 2, 170), x.range()[1] - 170);
  return (
    <g data-testid="band" data-style={loss ? "loss" : "saved"}>
      <rect x={left} y={0} width={Math.max(right - left, 1)} height={height} fill={`url(#${loss ? "hatch-loss" : "hatch-saved"})`} />
      <line x1={left} x2={left} y1={0} y2={height} stroke={COLORS.ink} strokeOpacity={0.3} />
      <line x1={right} x2={right} y1={0} y2={height} stroke={COLORS.ink} strokeOpacity={0.3} />
      <text x={centre} y={-14} textAnchor="middle" className="band-label">
        {loss && <tspan className="loss-word">Loss · </tspan>}{parts.join(" · ")}
      </text>
    </g>
  );
}

/** Stop markers drawn back to front: the oracle's tick, other rules, then fixed ef and
 * Budget Beam on top. */
const DRAW_ORDER: Method[] = ["fixed", "patience", "recall_target", "one_shot_staged", "one_shot",
  "one_shot_cap256", "one_shot_chosen", "one_shot_best", "fixed_matched", "budget_beam"];

export function PathChart({ doc, target, shown, methods, width, height }: {
  doc: Doc; target: string; shown: Shown[]; methods: Set<Method>; width: number; height: number;
}) {
  const k = doc.meta.k;
  const single = shown.length === 1;
  const w = width - MARGIN.left - MARGIN.right;
  const h = height - MARGIN.top - MARGIN.bottom;
  const domain = xDomainOf(doc, shown.map((s) => s.query));
  const x = scaleLog().domain(domain).range([0, w]).clamp(true);
  const paths = shown.map((s) => pathOf(s.query, k).filter((p) => p.dist <= domain[1] * 1.0001));
  const minRecall = Math.min(...paths.flatMap((p) => p.map((q) => q.recall)));
  const low = Math.max(0, Math.min(0.5, Math.floor(minRecall * 10 - 0.5) / 10));
  const y = scaleLinear().domain([low, 1]).range([h, 0]);
  const draw = line<PathPoint>().x((p) => x(p.dist)).y((p) => y(p.recall)).curve(curveStepAfter);
  const yTicks: number[] = [];
  for (let v = low; v <= 1.0001; v += 0.1) yTicks.push(Math.round(v * 10) / 10);
  const stop = (q: Query, m: Method) => stopOf(doc, q, target, m).stop;
  const s0 = shown[0];
  const fixed = single ? stop(s0.query, "fixed_matched") : null;
  const bb = single ? stop(s0.query, "budget_beam") : null;
  // End labels for All, nudged apart so none overlap.
  const ends = shown.map((_, i) => ({ i, y: y(paths[i][paths[i].length - 1].recall) }));
  ends.sort((a, b) => a.y - b.y);
  for (let j = 1; j < ends.length; j++) ends[j].y = Math.max(ends[j].y, ends[j - 1].y + 20);

  return (
    <svg width={width} height={height} data-testid="path-chart" data-lines={shown.length} role="img"
      aria-label="Search path: tie-aware recall at 10 against distances computed">
      <defs>
        <pattern id="hatch-saved" width={10} height={10} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width={10} height={10} fill={COLORS.bg} />
          <line x1={0} y1={0} x2={0} y2={10} stroke={COLORS.bb} strokeWidth={2} strokeOpacity={0.28} />
        </pattern>
        <pattern id="hatch-loss" width={8} height={8} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width={8} height={8} fill={COLORS.bg} />
          <line x1={0} y1={0} x2={0} y2={8} stroke={COLORS.ink} strokeWidth={1.5} strokeOpacity={0.45} />
          <line x1={0} y1={0} x2={8} y2={0} stroke={COLORS.ink} strokeWidth={1.5} strokeOpacity={0.45} />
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
            <line x1={x(v)} x2={x(v)} y1={h} y2={h + 6} stroke={COLORS.muted} />
            <text x={x(v)} y={h + 24} textAnchor="middle" className="tick">{v.toLocaleString("en-US")}</text>
          </g>
        ))}
        <text x={w / 2} y={h + 50} textAnchor="middle" className="axis-title">distances computed (log scale)</text>
        <text transform={`translate(${-56},${h / 2}) rotate(-90)`} textAnchor="middle" className="axis-title">
          tie-aware recall@{k}
        </text>
        {fixed && bb && <Band x={x} fixed={fixed} bb={bb} height={h} />}
        {shown.map((s, i) => (
          <path key={s.name} d={draw(paths[i]) ?? ""} fill="none" stroke={COLORS.ink} strokeWidth={single ? 2.25 : 2}
            strokeDasharray={s.dash} data-testid={`path-${s.name}`} />
        ))}
        {!single && ends.map(({ i, y: ly }) => (
          <g key={shown[i].name} transform={`translate(${w + 8},${ly})`} data-testid={`label-${shown[i].name}`}>
            <line x1={0} x2={30} y1={0} y2={0} stroke={COLORS.ink} strokeWidth={2} strokeDasharray={shown[i].dash} />
            <text x={38} y={0} dy="0.32em" className="line-label">{shown[i].label}</text>
          </g>
        ))}
        {single && s0.query.checkpoints.dist.map((dist, i) => dist <= domain[1] && (
          <circle key={i} cx={x(dist)} cy={y(s0.query.checkpoints.hits[i] / k)} r={3} fill={COLORS.bg}
            stroke={COLORS.muted} strokeWidth={1.3} />
        ))}
        {shown.map((s) => (
          <g key={`${s.name}-${s.query.test_index}`}>
            {(() => {
              const o = stop(s.query, "oracle");
              return methods.has("oracle") && o ? (
                <g data-testid={single ? "marker-oracle" : undefined} className="mark"
                  style={{ transform: `translate(${x(o.dist)}px, ${y(o.recall)}px)` }}>
                  <Glyph shape="tick" color={COLORS.oracle} hollow={false} r={single ? 7 : 6} />
                </g>
              ) : null;
            })()}
            {DRAW_ORDER.filter((m) => methods.has(m)).map((m) => {
              const st = stop(s.query, m);
              if (!st) return null;
              const style = STYLE[m];
              return (
                <g key={m} className="mark" data-testid={single ? `marker-${m}` : `marker-${m}-${s.name}`}
                  data-x={x(st.dist).toFixed(1)} style={{ transform: `translate(${x(st.dist)}px, ${y(st.recall)}px)` }}>
                  <Glyph shape={style.shape} color={style.color} hollow={style.hollow} r={single ? (m === "budget_beam" ? 10 : 8.5) : 7} />
                  {!single && m === "budget_beam" && <text y={-14} textAnchor="middle" className="pick-key">{s.key}</text>}
                </g>
              );
            })}
          </g>
        ))}
        {paths[0].length > 0 && paths.some((p) => p[p.length - 1].list < doc.meta.grid[doc.meta.grid.length - 1]) && single && (
          <text x={w + 10} y={y(paths[0][paths[0].length - 1].recall)} dy="0.32em" className="tick">→ L 1024</text>
        )}
      </g>
    </svg>
  );
}
