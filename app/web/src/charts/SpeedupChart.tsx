// The method comparison at exactly the target, one row per method: a marker, the method's
// name, a dot-and-interval track on a shared log axis, the value, its 95% interval and the
// record's verdict (copied from committed records, demo/recorded.py, or the groups file).
// Rows without a dot say why.
import type { ReactNode } from "react";
import * as Plot from "@observablehq/plot";
import type { AuthorRow, Doc, Measure, Method, Ratio, RecordedRow, RecordedSections, SectionStatus } from "@/lib/types";
import { COLORS, interval, methodName, STYLE, times, type Mode, type Shape } from "@/lib/data";
import { Swatch, plotSymbol } from "@/components/Glyph";
import { Badge } from "@/components/ui/card";
import { FONT, usePlot, useWidth } from "./usePlot";

import { screenText } from "@/lib/wording";

const TICKS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4];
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

/** One x domain for every row shown, always holding 1: it covers every value and every
 * interval end, so no dot or bar is ever cut off or drawn outside its track. */
export function domainOf(values: Ratio[]): [number, number] {
  let lo = 1, hi = 1;
  for (const v of values) {
    if (!v) continue;
    for (const x of v) if (x != null && x > 0) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  }
  return [lo / 1.08, hi * 1.08];
}

/** The comparison's name for a method: one name per row everywhere (lib/data methodName). */
export function comparisonName(method: Method, target?: Parameters<typeof methodName>[1]): string {
  return method === "fixed" ? "Fixed ef (plain search)" : methodName(method, target);
}

const sentence = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);

/** What a published row with no dot says, in one short line, and the full text for its
 * tooltip. An untimed tuned row keeps its status and its record's counted ratio (Budget
 * Beam over it in distances on half B), never shown as a speedup. */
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

interface StripProps { v: Ratio; domain: [number, number]; width: number; color: string; shape: Shape; hollow: boolean; big?: boolean; dashed?: boolean }

export function Strip({ v, domain, width, color, shape, hollow, big, dashed }: StripProps) {
  const ref = usePlot(() => Plot.plot({
    width, height: ROW_H, marginLeft: PAD, marginRight: PAD, marginTop: 0, marginBottom: 0, style: FONT, clip: true,
    x: { type: "log", domain, axis: null }, y: { domain: [-1, 1], axis: null }, r: { type: "identity" },
    marks: [
      Plot.ruleX(TICKS.filter((t) => t >= domain[0] && t <= domain[1] && t !== 1), { stroke: COLORS.grid }),
      Plot.ruleX([1], { stroke: COLORS.muted, strokeWidth: 1.5 }),
      v && v[1] !== null && v[2] !== null ? Plot.ruleY([0], { x1: v[1], x2: v[2], stroke: color, strokeWidth: 2.5, strokeDasharray: dashed ? "4 3" : undefined }) : null,
      v ? Plot.dot([0], { x: v[0], y: 0, symbol: plotSymbol(shape), r: big ? 8.5 : 7, fill: hollow ? COLORS.surface : color, stroke: hollow ? color : COLORS.surface, strokeWidth: hollow ? 2.2 : 1.5 }) : null,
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

/** One row of the comparison. `value` is null when the row has no dot (`note` says why);
 * `recall` is [method, reference] mean recall (the group rows). */
export interface CompareRow {
  method: Method; name: string; value: Ratio; verdict?: string | null;
  /** Group rows: the cost and recall in words, shown instead of a verdict. */
  reading?: string;
  note?: {short: string; full: string}; recall?: [number | null | undefined, number | null | undefined];
  extra?: ReactNode; below?: ReactNode; tuned?: boolean;
}

const GRID = "grid grid-cols-[minmax(200px,270px)_minmax(170px,1fr)_64px_96px_62px] items-center gap-x-4";
const GRID_RECALL = "grid grid-cols-[minmax(190px,250px)_minmax(150px,1fr)_64px_96px_112px_176px] items-center gap-x-4";
const HEAD = "border-b border-line bg-chrome/60 px-6 py-2 text-sm font-medium text-muted";
const ROW = "border-b border-line/70 px-6 hover:bg-hover/60";

/** Budget Beam first, then the other rows ranked by value (exact ties keep their order; rows
 * without a dot follow). `recall`: the group layout, with mean recalls and, instead of a
 * verdict, each row's cost and recall in words (`reading`); its ratio column says "ratio". */
export function CompareTable({rows, mode, recall, testId, rowTestId, domain: given}: {
  rows: CompareRow[]; mode: Mode; recall?: boolean; testId: string; rowTestId: string; domain?: [number, number];
}) {
  const grid = recall ? GRID_RECALL : GRID;
  const domain = given ?? domainOf(rows.map(r => r.value));
  const [ref, width] = useWidth<HTMLSpanElement>();
  const byValue = (a: CompareRow, b: CompareRow) => a.value && b.value ? b.value[0] - a.value[0] : a.value ? -1 : b.value ? 1 : 0;
  const ranked = [...rows.filter(r => r.method === "budget_beam"), ...rows.filter(r => r.method !== "budget_beam").sort(byValue)];
  return (
    <div data-testid={testId} data-mode={mode} className={recall ? "min-w-[880px]" : "min-w-[720px]"}>
      <div className={`${grid} ${HEAD}`}>
        <span>Method</span>
        <span ref={ref} />
        <span className="text-right leading-tight" data-testid="ratio-header">{recall ? (mode === "time" ? "Time ratio" : "Distance ratio") : "Speedup"}</span>
        <span className="text-right">95% CI</span>
        {recall && <span className="text-right leading-tight">Mean recall<br />method / reference</span>}
        <span className="text-right">{recall ? (mode === "time" ? "Time · recall" : "Distances · recall") : "Verdict"}</span>
      </div>
      {ranked.map((r) => {
        const style = STYLE[r.method];
        const v = r.value;
        const ours = r.method === "budget_beam";
        const oracle = r.method === "oracle";
        return (
          <div key={r.method} className={`${ROW}${ours ? " bg-accent/5" : ""}`} style={{ minHeight: ROW_H }}
            data-testid={`${rowTestId}-${r.method}`} data-method={r.method} data-status={v ? "available" : "note"}
            data-value={v ? v[0].toFixed(4) : ""} data-note={r.note?.full ?? ""} data-tuned={r.tuned ? "1" : "0"}
            data-reading={v && recall ? `${times(v[0])} · ${r.reading ?? ""} (${r.recall?.[0]?.toFixed(3) ?? "–"} / ${r.recall?.[1]?.toFixed(3) ?? "–"})` : undefined}>
            <div className={grid}>
              <span className={`flex min-w-0 items-center gap-2 py-1 ${ours ? "font-semibold" : ""}`}>
                <Swatch shape={oracle ? "circle" : style.shape} color={style.color} hollow={style.hollow || oracle} />
                <span className="whitespace-normal leading-tight" data-testid="method-name">{r.name}</span>
                {r.tuned && <Badge tone="tuned" title="Chosen on calibration queries. a labelled tuned row, never the headline">tuned</Badge>}
                {r.extra}
              </span>
              <span className="relative flex min-w-0 items-center">
                {width > 0 && v && <Strip v={v} domain={domain} width={width} color={style.color} shape={oracle ? "circle" : style.shape === "tick" ? "circle" : style.shape}
                  hollow={style.hollow || oracle} big={ours} dashed={oracle} />}
                {!v && r.note && <span className="block min-w-0 px-3 py-1 text-sm text-muted" data-testid={`note-${r.method}`} title={r.note.full}>{r.note.short}</span>}
              </span>
              <span className={`num ${ours ? "font-semibold text-accent" : ""}`}>{v ? times(v[0]) : ""}</span>
              <span className="num text-muted">{interval(v)}</span>
              {recall && <span className="num text-sm" aria-label="Method and reference mean recall">
                {v && r.recall ? `${r.recall[0]?.toFixed(3) ?? "–"} / ${r.recall[1]?.toFixed(3) ?? "–"}` : ""}</span>}
              <span className="text-right text-sm text-muted" data-testid={recall ? "reading" : "verdict"}>{v ? (recall ? r.reading ?? "" : r.verdict ?? "") : ""}</span>
            </div>
            {r.below}
          </div>
        );
      })}
      <div className={`${grid} px-6 pt-1`}>
        <span />
        <span className="flex flex-col">
          {width > 0 && <Axis domain={domain} width={width} />}
          <span className="whitespace-nowrap pt-1 text-center text-sm text-muted">{mode === "time" ? "Above 1× means faster than the fastest plain search" : "Above 1× means fewer distances than fixed ef"} · log scale</span>
        </span>
        <span /><span />{recall && <span />}<span />
      </div>
    </div>
  );
}

/** The published whole-benchmark rows (doc.targets[t].recorded), the authors' code and the
 * section statuses. */
export function SpeedupChart({ doc, target, mode }: { doc: Doc; target: string; mode: Mode }) {
  const t = doc.targets[target];
  const rec = t.recorded;
  const authors = rec.authors?.rows ?? [];
  const sections = {...doc.meta.sections, ...rec.sections};
  const authorsStatus = sections.authors ?? rec.authors;
  const domain = domainOf([...rec.rows, ...authors].map(r => value(r, mode)));
  const rows: CompareRow[] = rec.rows.map(r => {
    const v = value(r, mode);
    return {method: r.method, name: comparisonName(r.method, t), value: v, tuned: r.tuned,
      verdict: measure(r, mode)?.verdict, note: v ? undefined : rowNote(r, mode)};
  });
  return (
    <div data-testid="speedup" data-mode={mode}>
      <CompareTable rows={rows} mode={mode} testId="speedup-rows" rowTestId="speedup-row" domain={domain} />
      {authors.length > 0 && <Authors target={target} mode={mode} rows={authors} domain={domain} section={sections.authors} />}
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

const AUTHOR_GRID = "grid grid-cols-[minmax(200px,270px)_minmax(170px,1fr)_64px_96px_62px] items-center gap-x-4";

function Authors({ target, mode, rows, domain, section }: {
  target: string; mode: Mode; rows: AuthorRow[]; domain: [number, number]; section?: SectionStatus;
}) {
  const [ref, width] = useWidth<HTMLSpanElement>();
  return (
    <div className="mt-6 border-t border-line pt-5" data-testid="authors">
      <div className="px-6">
        <h3 className="text-base font-semibold">The authors' code</h3>
        {section && <p className="mt-1 text-sm text-muted" data-testid="recorded-section-authors">
          {section.status}{section.reason && ` · ${screenText(section.reason)}`}
        </p>}
        <p className="mt-0.5 max-w-[75ch] text-sm text-muted">Their graph and kernel, over their own plain HNSW at the mean recall each method reached for declared target {Number(target).toFixed(2)}. Ratios within their codebase only.</p>
      </div>
      <div className="mt-3 min-w-[720px]">
          <div className={`${AUTHOR_GRID} ${HEAD}`}>
            <span>Method</span><span ref={ref} />
            <span className="text-right">Speedup</span><span className="text-right">At recall</span><span />
          </div>
          {rows.map((r) => {
            const m = mode === "time" ? r.time : r.dist;
            const v = m && m.in_range && r.status === "recorded" ? m.ratio : null;
            const recall = r.copied?.recall_mean;
            return (
              <div key={r.method} className={`${AUTHOR_GRID} ${ROW}`} style={{ minHeight: ROW_H }}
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
                  {!v && <span className="block min-w-0 px-3 py-1 text-sm text-muted" title={r.copied?.refused ?? undefined}><span className="truncate">{authorNote(r)}</span></span>}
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
