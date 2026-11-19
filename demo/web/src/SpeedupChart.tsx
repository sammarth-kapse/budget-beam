import { scaleLog, type ScaleLogarithmic } from "d3-scale";
import type { AuthorRow, Doc, Measure, Ratio, RecordedRow } from "./types";
import { capText, COLORS, STYLE, x as times } from "./data";
import { Glyph } from "./Mark";
import type { Mode } from "./MethodTable";

const ROW = 34;
const LABEL_W = 300;
const VALUE_W = 186;
const TICKS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4];

function measure(row: { time?: Measure | null; dist?: Measure | null }, mode: Mode): Measure | null {
  return (mode === "time" ? row.time : row.dist) ?? null;
}

function value(row: { time?: Measure | null; dist?: Measure | null }, mode: Mode): Ratio {
  const m = measure(row, mode);
  return m && m.in_range ? m.ratio : null;
}

/** One x domain for both blocks at this target and switch position, always holding 1. */
export function domainOf(rows: { time?: Measure | null; dist?: Measure | null }[], mode: Mode): [number, number] {
  let lo = 1, hi = 1;
  for (const r of rows) {
    const v = value(r, mode);
    if (!v) continue;
    lo = Math.min(lo, v[1] ?? v[0], v[0]);
    hi = Math.max(hi, v[2] ?? v[0], v[0]);
  }
  return [Math.max(0.3, lo / 1.08), hi * 1.08];
}

function intervalText(r: Ratio): string {
  if (!r) return "";
  return r[1] === null || r[2] === null ? "no interval" : `[${r[1].toFixed(2)}, ${r[2].toFixed(2)}]`;
}

function Axis({ x, height, top }: { x: ScaleLogarithmic<number, number>; height: number; top?: boolean }) {
  const [a, b] = x.domain();
  const ticks = TICKS.filter((v) => v >= a && v <= b);
  return (
    <g>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={x(v)} x2={x(v)} y1={0} y2={height} stroke={v === 1 ? COLORS.ink : COLORS.grid}
            strokeWidth={v === 1 ? 1.5 : 1} data-testid={v === 1 ? "line-at-1" : undefined} />
          {top !== false && <text x={x(v)} y={height + 22} textAnchor="middle" className="tick">{v === 1 ? "1×" : v}</text>}
        </g>
      ))}
    </g>
  );
}

function rowLabel(r: RecordedRow): string {
  if (r.method === "one_shot_chosen") return `One-shot, ${r.chosen_cap === undefined ? "cap per target" : capText(r.chosen_cap)} (half A)`;
  if (r.method === "one_shot_best") return `One-shot best${r.best_cap !== undefined && r.best_cap !== null ? `, ${capText(r.best_cap)}` : ""}`;
  if (r.method === "fixed") return "Fixed ef (plain search)";
  if (r.method === "oracle") return "Oracle (sees true recall)";
  return STYLE[r.method].label;
}

/** What a row with no dot says, written in the row: a status line, and for an untimed
 * tuned row the counted ratio of its record (Budget Beam over it, not a speedup). */
function rowNote(r: RecordedRow, mode: Mode): [string, string] {
  if (r.method === "oracle" && mode === "time") return ["distances only: a bound, not timed", ""];
  if (r.status === "no record") return ["no record", ""];
  const m = measure(r, mode);
  if (r.counted) {
    const c = r.counted.ratio
      ? `counted: its distances / Budget Beam's ${times(r.counted.ratio[0])} ${intervalText(r.counted.ratio)}` : "";
    return [r.status, c];
  }
  if (!m || !m.in_range) return ["out of range", ""];
  return ["", ""];
}

export function SpeedupChart({ doc, target, mode, width }: { doc: Doc; target: string; mode: Mode; width: number }) {
  const rec = doc.targets[target].recorded;
  const authors = rec.authors?.rows ?? [];
  const domain = domainOf([...rec.rows, ...authors], mode);
  const plotW = width - LABEL_W - VALUE_W;
  const x = scaleLog().domain(domain).range([0, plotW]);
  const rows = [...rec.rows].sort((a, b) => {
    const va = value(a, mode), vb = value(b, mode);
    if (va && vb) return vb[0] - va[0];
    return va ? -1 : vb ? 1 : 0;
  });
  const h = rows.length * ROW;
  return (
    <div className="speedup" data-testid="speedup" data-mode={mode}>
      <h2>Speedup over the fastest plain search at exactly {Number(target).toFixed(2)} recall,
        all {doc.meta.n.toLocaleString("en-US")} held-out queries <span className="dim">(recorded, quiet machine)</span></h2>
      <p className="sub">{mode === "time" ? "time, the fastest plain search = 1 (fixed ef here)" : "distances computed, fixed ef = 1 (counted)"} · right of the line: fewer than plain search</p>
      <svg width={width} height={h + 34} role="img" aria-label="Recorded speedup per method">
        <g transform={`translate(${LABEL_W},6)`}>
          <Axis x={x} height={h} />
          {rows.map((r, i) => {
            const v = value(r, mode);
            const style = STYLE[r.method];
            const y = i * ROW + ROW / 2;
            const note = rowNote(r, mode);
            const ours = r.method === "budget_beam";
            return (
              <g key={r.method} data-testid={`speedup-row-${r.method}`} data-value={v ? v[0].toFixed(4) : ""}
                data-note={note.join(" ")} data-tuned={r.tuned ? "1" : "0"}>
                <text x={-14} y={y} dy="0.32em" textAnchor="end" className={`row-label${ours ? " ours" : ""}`}>
                  {rowLabel(r)}{r.tuned && <tspan className="tag-text"> · tuned</tspan>}
                </text>
                {v ? (
                  <>
                    <g className="mark" style={{ transform: `translate(${x(v[0])}px, ${y}px)` }}>
                      {v[1] !== null && v[2] !== null && (
                        <line x1={x(v[1]) - x(v[0])} x2={x(v[2]) - x(v[0])} y1={0} y2={0} stroke={style.color}
                          strokeWidth={2.5} strokeDasharray={r.method === "oracle" ? "4 3" : undefined} />
                      )}
                      <Glyph shape={r.method === "oracle" ? "circle" : style.shape} color={style.color}
                        hollow={style.hollow || r.method === "oracle"} r={ours ? 9 : 7} />
                    </g>
                    <text x={plotW + 14} y={y} dy="0.32em" className={`value${ours ? " ours" : ""}`}>
                      {times(v[0])} <tspan className="dim">{intervalText(v)}</tspan>
                    </text>
                  </>
                ) : (
                  <text x={8} y={note[1] ? y - 8 : y} dy="0.32em" className="row-note" data-testid={`note-${r.method}`}>
                    {note[0]}
                    {note[1] && <tspan x={8} dy={17} className="counted">{note[1]}</tspan>}
                  </text>
                )}
              </g>
            );
          })}
        </g>
      </svg>
      <Authors doc={doc} target={target} mode={mode} rows={authors} width={width} x={x} />
    </div>
  );
}

function authorNote(r: AuthorRow): string {
  if (r.status === "refused") return `refused: ${(r.copied?.refused ?? "").split(",")[0]}`;
  if (r.status === "no record") return "no record";
  return "out of range";
}

function Authors({ doc, target, mode, rows, width, x }: {
  doc: Doc; target: string; mode: Mode; rows: AuthorRow[]; width: number; x: ScaleLogarithmic<number, number>;
}) {
  const present = doc.targets[target].recorded.authors !== null;
  const plotW = width - LABEL_W - VALUE_W;
  const h = rows.length * ROW;
  return (
    <div className="authors" data-testid="authors" data-present={present ? "1" : "0"}>
      <h3>The authors' code <span className="dim">(their graph, their kernel): speedup over their own plain HNSW at the recall it reached</span></h3>
      {!present ? (
        <p className="sub" data-testid="authors-none">not run on this graph (their code searches HNSW only; run on MS MARCO 1M and GIST1M)</p>
      ) : (
        <svg width={width} height={h + 34} role="img" aria-label="The authors' methods over their own plain HNSW">
          <g transform={`translate(${LABEL_W},6)`}>
            <Axis x={x} height={h} />
            {rows.map((r, i) => {
              const m = mode === "time" ? r.time : r.dist;
              const v = m && m.in_range && r.status === "recorded" ? m.ratio : null;
              const y = i * ROW + ROW / 2;
              const recall = r.copied?.recall_mean;
              return (
                <g key={r.method} data-testid={`author-row-${r.method}`} data-value={v ? v[0].toFixed(4) : ""}>
                  <text x={-14} y={y} dy="0.32em" textAnchor="end" className="row-label">
                    {r.label}{r.setting.startsWith("not") ? " *" : ""}
                  </text>
                  {v ? (
                    <>
                      <g className="mark" style={{ transform: `translate(${x(v[0])}px, ${y}px)` }}>
                        {v[1] !== null && v[2] !== null && (
                          <line x1={x(v[1]) - x(v[0])} x2={x(v[2]) - x(v[0])} y1={0} y2={0} stroke={COLORS.authors} strokeWidth={2.5} />
                        )}
                        <rect x={-6.5} y={-6.5} width={13} height={13} fill={COLORS.authors} stroke={COLORS.bg} strokeWidth={1.5} />
                      </g>
                      <text x={plotW + 14} y={y} dy="0.32em" className="value">
                        {times(v[0])} <tspan className="dim">at {recall?.toFixed(3)}</tspan>
                      </text>
                    </>
                  ) : (
                    <text x={8} y={y} dy="0.32em" className="row-note">{authorNote(r)}</text>
                  )}
                </g>
              );
            })}
          </g>
        </svg>
      )}
      {present && <p className="sub">"at": the mean recall the method reached for declared target {Number(target).toFixed(2)} · * efSearch 1024, not the authors' setting · ratios within their codebase only</p>}
    </div>
  );
}
