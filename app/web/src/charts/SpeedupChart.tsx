// Recorded speedups at exactly the target (copied from committed records, demo/recorded.py):
// one row per method, a Plot strip with its dot and interval on a shared log axis, and
// the numbers in their own right-aligned columns. Rows without a dot say why.
import * as Plot from "@observablehq/plot";
import type { AuthorRow, Doc, Measure, Ratio, RecordedRow, RecordedSections, SectionStatus } from "@/lib/types";
import { capText, COLORS, interval, STYLE, times, type Mode } from "@/lib/data";
import { Swatch } from "@/components/Glyph";
import { Badge } from "@/components/ui/card";
import { FONT, usePlot, useWidth } from "./usePlot";

import { screenText } from "@/lib/wording";

const TICKS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4];
const PAD = 12;
const ROW_H = 38;

type Row = { time?: Measure | null; dist?: Measure | null };

function measure(row: Row, mode: Mode): Measure | null {
  return (mode === "time" ? row.time : row.dist) ?? null;
}

function value(row: Row, mode: Mode): Ratio {
  const m = measure(row, mode);
  return m && m.in_range ? m.ratio : null;
}

/** One x domain for both blocks at this target and switch position, always holding 1. */
export function domainOf(rows: Row[], mode: Mode): [number, number] {
  let lo = 1, hi = 1;
  for (const r of rows) {
    const v = value(r, mode);
    if (!v) continue;
    lo = Math.min(lo, v[1] ?? v[0], v[0]);
    hi = Math.max(hi, v[2] ?? v[0], v[0]);
  }
  return [Math.max(0.3, lo / 1.08), hi * 1.08];
}

function rowLabel(r: RecordedRow): string {
  if (r.method === "one_shot_chosen") return r.chosen_cap === undefined || r.chosen_cap === null ? "One-shot, cap per target" : `One-shot, ${capText(r.chosen_cap)}`;
  if (r.method === "one_shot_best") return `${STYLE[r.method].label}${r.best_cap !== undefined && r.best_cap !== null ? `, ${capText(r.best_cap)}` : ""}`;
  if (r.method === "fixed") return "Fixed ef (plain search)";
  return STYLE[r.method].label;
}

const sentence = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);

/** What a row with no dot says, in one short line, and the full text for its tooltip.
 * An untimed tuned row keeps its status and its record's counted ratio (Budget Beam over
 * it in distances on half B), never shown as a speedup. */
function rowNote(r: RecordedRow, mode: Mode): { short: string; full: string } {
  if (r.method === "oracle" && mode === "time") return { short: "Distances only", full: "The oracle sees the true recall: a bound, not a rule, and it is not timed." };
  if (r.status === "no record") return { short: "No record", full: "No committed record for this row." };
  const m = measure(r, mode);
  if (r.status.startsWith("not run for this graph")) {
    const detail = screenText(r.status);
    return {short: detail, full: detail};
  }
  if (mode === "dist" && !m && r.counted?.status) {
    const detail = screenText([r.counted.status, r.counted.reason].filter(Boolean).join(" · "));
    return {short: detail, full: detail};
  }
  if (r.counted) {
    const c = r.counted.ratio;
    const counted = c ? `Distance ratio vs Budget Beam: ${times(c[0])}` : "";
    return { short: sentence(screenText(r.status)),
      full: [sentence(screenText(r.status)), c ? `${counted} (${interval(c)}), counted on test queries.` : ""].filter(Boolean).join(". ") };
  }
  if (!m || !m.in_range) return { short: "Out of range", full: "The recorded curve does not cover this recall target." };
  if (!m.ratio) return { short: "Unavailable", full: "The record contains no ratio for this measure." };
  return { short: "", full: "" };
}

interface StripProps { v: Ratio; domain: [number, number]; width: number; color: string; shape: "circle" | "diamond" | "triangle" | "square" | "hexagon"; hollow: boolean; big?: boolean; dashed?: boolean }

export function Strip({ v, domain, width, color, shape, hollow, big, dashed }: StripProps) {
  const ref = usePlot(() => Plot.plot({
    width, height: ROW_H, marginLeft: PAD, marginRight: PAD, marginTop: 0, marginBottom: 0, style: FONT,
    x: { type: "log", domain, axis: null }, y: { domain: [-1, 1], axis: null }, r: { type: "identity" },
    marks: [
      Plot.ruleX(TICKS.filter((t) => t >= domain[0] && t <= domain[1] && t !== 1), { stroke: COLORS.grid }),
      Plot.ruleX([1], { stroke: COLORS.muted, strokeWidth: 1.5 }),
      v && v[1] !== null && v[2] !== null ? Plot.ruleY([0], { x1: v[1], x2: v[2], stroke: color, strokeWidth: 2.5, strokeDasharray: dashed ? "4 3" : undefined }) : null,
      v ? Plot.dot([0], { x: v[0], y: 0, symbol: shape, r: big ? 8.5 : 7, fill: hollow ? COLORS.surface : color, stroke: hollow ? color : COLORS.surface, strokeWidth: hollow ? 2.2 : 1.5 }) : null,
    ],
  }), [v, domain, width, color, shape, hollow, big, dashed]);
  return <div ref={ref} className="plot" style={{ width, height: ROW_H }} />;
}

/** Ticks at least 36 px apart (1 always kept), left to right. */
function spaced(domain: [number, number], width: number): number[] {
  const inner = width - 2 * PAD;
  const px = (t: number) => (Math.log(t / domain[0]) / Math.log(domain[1] / domain[0])) * inner;
  const all = TICKS.filter((t) => t >= domain[0] && t <= domain[1]);
  const out: number[] = [];
  for (const t of all) {
    const near = out.length ? px(t) - px(out[out.length - 1]) : Infinity;
    if (t === 1) {
      while (out.length && px(1) - px(out[out.length - 1]) < 36) out.pop();
      out.push(t);
    } else if (near >= 36 && (t < 1 || px(t) - px(1) >= 36)) out.push(t);
  }
  return out;
}

export function Axis({ domain, width }: { domain: [number, number]; width: number }) {
  const ref = usePlot(() => Plot.plot({
    width, height: 26, marginLeft: PAD, marginRight: PAD, marginTop: 0, marginBottom: 20, style: FONT,
    x: { type: "log", domain, ticks: spaced(domain, width), tickFormat: (t: number) => (t === 1 ? "1×" : String(t)), label: null, tickSize: 4 },
    marks: [Plot.ruleX([1], { stroke: COLORS.muted, strokeWidth: 1.5 })],
  }), [domain, width]);
  return <div ref={ref} className="plot" style={{ width, height: 26 }} />;
}

const GRID = "grid grid-cols-[minmax(190px,250px)_minmax(180px,1fr)_64px_96px_62px] items-center gap-x-4";
const HEAD = `${GRID} border-b border-line bg-chrome/60 px-6 py-2 text-sm font-medium text-muted`;
const ROW = `${GRID} border-b border-line/70 px-6 hover:bg-hover/60`;

function useStripWidth() {
  const [ref, width] = useWidth<HTMLDivElement>();
  return [ref, width] as const;
}

export function SpeedupChart({ doc, target, mode }: { doc: Doc; target: string; mode: Mode }) {
  const rec = doc.targets[target].recorded;
  const authors = rec.authors?.rows ?? [];
  const sections = {...doc.meta.sections, ...rec.sections};
  const authorsStatus = sections.authors ?? rec.authors;
  const domain = domainOf([...rec.rows, ...authors], mode);
  const [ref, width] = useStripWidth();
  const rows = [...rec.rows].sort((a, b) => {
    const va = value(a, mode), vb = value(b, mode);
    if (va && vb) return vb[0] - va[0];
    return va ? -1 : vb ? 1 : 0;
  });
  return (
    <div data-testid="speedup" data-mode={mode} className="min-w-[720px]">
      <div className={HEAD}>
        <span>Method</span>
        <span ref={ref} />
        <span className="text-right">Speedup</span>
        <span className="text-right">95% CI</span>
        <span className="text-right">Verdict</span>
      </div>
      {rows.map((r) => {
        const v = value(r, mode);
        const style = STYLE[r.method];
        const note = v ? {short: "", full: ""} : rowNote(r, mode);
        const ours = r.method === "budget_beam";
        const m = measure(r, mode);
        return (
          <div key={r.method} className={`${ROW}${ours ? " bg-accent/5" : ""}`} style={{ minHeight: ROW_H }}
            data-testid={`speedup-row-${r.method}`} data-value={v ? v[0].toFixed(4) : ""} data-note={note.full} data-tuned={r.tuned ? "1" : "0"}>
            <span className={`flex min-w-0 items-center gap-2 ${ours ? "font-semibold" : ""}`}>
              <Swatch shape={r.method === "oracle" ? "circle" : style.shape} color={style.color} hollow={style.hollow || r.method === "oracle"} />
              <span className="whitespace-normal leading-tight" title={rowLabel(r)}>{rowLabel(r)}</span>
              {r.tuned && <Badge tone="tuned" title="Chosen on calibration queries. a labelled tuned row, never the headline">tuned</Badge>}
            </span>
            <span className="relative flex min-w-0 items-center">
              {width > 0 && v && <Strip v={v} domain={domain} width={width} color={style.color} shape={r.method === "oracle" ? "circle" : style.shape === "tick" ? "circle" : style.shape}
                hollow={style.hollow || r.method === "oracle"} big={ours} dashed={r.method === "oracle"} />}
              {!v && (
                <span className="block min-w-0 py-1 px-3 text-sm text-muted" data-testid={`note-${r.method}`} title={note.full}>
                  <span>{note.short}</span>
                </span>
              )}
            </span>
            <span className={`num ${ours ? "font-semibold text-accent" : ""}`}>{v ? times(v[0]) : ""}</span>
            <span className="num text-muted">{interval(v)}</span>
            <span className="text-right text-sm text-muted">{v ? m?.verdict ?? "" : ""}</span>
          </div>
        );
      })}
      <div className={`${GRID} px-6 pt-1`}>
        <span />
        <span className="flex flex-col">
          {width > 0 && <Axis domain={domain} width={width} />}
          <span className="pt-1 text-center text-sm text-muted">{mode === "time" ? "Above 1× means faster search" : "Above 1× means fewer distances"} · log scale</span>
        </span>
        <span /><span /><span />
      </div>
      {authors.length > 0 && <Authors target={target} mode={mode} rows={authors} domain={domain} width={width} section={sections.authors} />}
      {authors.length === 0 && authorsStatus?.status && <div className="mx-6 mt-5 border-t border-line pt-4" data-testid="authors">
        <h3 className="font-semibold">The authors' code</h3>
        <p className="mt-1 text-sm text-muted" data-testid="recorded-section-authors">
          {authorsStatus.status}{authorsStatus.reason && ` · ${screenText(authorsStatus.reason)}`}</p>
      </div>}
      <AdditionalRecords sections={sections} />
    </div>
  );
}

const ADDITIONAL_SECTIONS = [
  ["tuned_pareto", "Tuned Pareto"],
  ["one_shot_best", "Best tuned one-shot"],
  ["tuned_counted", "Tuned counts"],
  ["k", "Other values of k"],
  ["holdout", "Holdout comparison"],
  ["loaded", "Loaded benchmark"],
  ["realload", "Real load"],
  ["overhead", "Overhead"],
  ["ssd", "SSD"],
] as const;

function AdditionalRecords({sections}: {sections: RecordedSections}) {
  const entries = ADDITIONAL_SECTIONS.flatMap(([id, name]) => sections[id] ? [{id, name, ...sections[id]}] : []);
  if (!entries.length) return null;
  return <div className="mx-6 mt-4 border-t border-line pt-4">
    <h3 className="font-semibold">Additional benchmark records</h3>
    <dl className="mt-2 grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2">
      {entries.map(({id, name, status, reason}) => <div key={id} data-testid={`recorded-section-${id}`}>
        <dt className="font-medium">{name}</dt>
        <dd className="text-muted">{status}{reason && ` · ${screenText(reason)}`}</dd>
      </div>)}
    </dl>
  </div>;
}

function authorNote(r: AuthorRow): string {
  if (r.status === "refused") return `Refused: ${(r.copied?.refused ?? "").split(",")[0]}`;
  if (r.status === "no record") return "No record";
  return "Out of range";
}

function Authors({ target, mode, rows, domain, width, section }: {
  target: string; mode: Mode; rows: AuthorRow[]; domain: [number, number]; width: number; section?: SectionStatus;
}) {
  return (
    <div className="mt-6 border-t border-line pt-5" data-testid="authors">
      <div className="px-6">
        <h3 className="text-base font-semibold">The authors' code</h3>
        {section && <p className="mt-1 text-sm text-muted" data-testid="recorded-section-authors">
          {section.status}{section.reason && ` · ${screenText(section.reason)}`}
        </p>}
        <p className="mt-0.5 max-w-[75ch] text-sm text-muted">Their graph and kernel, over their own plain HNSW at the mean recall each method reached for declared target {Number(target).toFixed(2)}. Ratios within their codebase only.</p>
      </div>
      <div className="mt-3">
          <div className={HEAD}>
            <span>Method</span><span />
            <span className="text-right">Speedup</span><span className="text-right">At recall</span><span />
          </div>
          {rows.map((r) => {
            const m = mode === "time" ? r.time : r.dist;
            const v = m && m.in_range && r.status === "recorded" ? m.ratio : null;
            const recall = r.copied?.recall_mean;
            return (
              <div key={r.method} className={ROW} style={{ minHeight: ROW_H }}
                data-testid={`author-row-${r.method}`} data-value={v ? v[0].toFixed(4) : ""}>
                <span className="flex min-w-0 items-center gap-2">
                  <Swatch shape="square" color={COLORS.authors} hollow={false} />
                  <span className="flex min-w-0 flex-col leading-tight">
                    <span className="truncate">{r.label.replace(/, efSearch 1024$/, "")}</span>
                    {r.setting.startsWith("not") && <span className="truncate text-sm text-muted" title="efSearch 1024: not the authors' setting">efSearch 1024 · not their setting</span>}
                  </span>
                </span>
                <span className="relative flex min-w-0 items-center">
                  {width > 0 && v && <Strip v={v} domain={domain} width={width} color={COLORS.authors} shape="square" hollow={false} />}
                  {!v && <span className="block min-w-0 py-1 px-3 text-sm text-muted" title={r.copied?.refused ?? undefined}><span className="truncate">{authorNote(r)}</span></span>}
                </span>
                <span className="num">{v ? times(v[0]) : ""}</span>
                <span className="num text-muted">{v && recall !== undefined ? recall.toFixed(3) : ""}</span>
                <span />
              </div>
            );
          })}
      </div>
    </div>
  );
}
