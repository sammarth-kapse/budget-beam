// Reading the export and the live answers. Nothing here decides a stop: stops, recalls,
// decisions, picks and recorded values are all in the JSON (or the live answer); this
// file decodes the path, names things and formats numbers.
import type { Doc, Knob, LiveAnswer, Method, Path, Query, Ratio, Stop, Target } from "./types";

import { MATCHED, screenText } from "./wording";

export const TARGET_KEYS = ["0.9", "0.92", "0.95", "0.97", "0.98", "0.99"] as const;
export type TargetKey = (typeof TARGET_KEYS)[number];
export type Mode = "time" | "dist";

export const SSD_EXPERIMENT = "msmarco1m_vamana_ssd";
/** What Results and Live search open on, on every load and reload; each page then keeps its own
 * graph and target while the app stays open (Time / Distances is shared). */
export const PAGE_DEFAULTS = {
  results: { exp: "msmarco1m_nsg", target: "0.97" },
  live: { exp: "msmarco1m", target: "0.97" },
} as const satisfies Record<string, { exp: string; target: TargetKey }>;
export type PageScope = keyof typeof PAGE_DEFAULTS;
/** Live search: the sample pinned at the top of its Difficulty's list, and selected when that
 * Difficulty is chosen, wherever the groups file counts it as a member of that group at the
 * graph and target (matched on its text). It is pinned from the group, not taken from the
 * curated samples: the curated list follows it unchanged, without a duplicate. */
export const LIVE_FIRST_SAMPLE: Partial<Record<string, string>> = {
  hard: "how big is a nether portal?",
  easy: "define pragmatic idealism",
};
export const EXPERIMENTS: { id: string; label: string; dataset: string; graph: string }[] = [
  { id: "msmarco1m", label: "MS MARCO 1M · HNSW", dataset: "MS MARCO 1M", graph: "HNSW" },
  { id: "msmarco1m_nsg", label: "MS MARCO 1M · NSG", dataset: "MS MARCO 1M", graph: "NSG" },
  { id: "msmarco1m_vamana", label: "MS MARCO 1M · Vamana", dataset: "MS MARCO 1M", graph: "Vamana" },
  { id: "gist1m", label: "GIST1M · HNSW", dataset: "GIST1M", graph: "HNSW" },
  { id: SSD_EXPERIMENT, label: "MS MARCO 1M · Vamana · SSD, real reads", dataset: "MS MARCO 1M", graph: "Vamana" },
];
export const labelOf = (id: string) => EXPERIMENTS.find((e) => e.id === id)?.label ?? id;

// Plot marks and SVG swatches use the same theme tokens as the rest of the app.
export const COLORS = {
  chrome: "rgb(var(--chrome))",
  surface: "rgb(var(--surface))",
  ink: "rgb(var(--ink))",
  muted: "rgb(var(--muted))",
  grid: "rgb(var(--grid))",
  control: "rgb(var(--control))",
  trace: "rgb(var(--trace))",
  bb: "rgb(var(--accent))",
  fixed: "rgb(var(--fixed))",
  oneShot: "rgb(var(--one-shot))",
  recallTarget: "rgb(var(--recall-target))",
  patience: "rgb(var(--patience))",
  authors: "rgb(var(--authors))",
  graphHnsw: "rgb(var(--graph-hnsw))",
  graphNsg: "rgb(var(--graph-nsg))",
  graphVamana: "rgb(var(--graph-vamana))",
};

export type Shape = "circle" | "diamond" | "beam" | "triangle" | "square" | "tick" | "hexagon";

export interface MethodStyle { label: string; color: string; shape: Shape; hollow: boolean; tuned: boolean }

export const STYLE: Record<Method, MethodStyle> = {
  fixed_matched: { label: MATCHED, color: COLORS.fixed, shape: "circle", hollow: false, tuned: false },
  fixed: { label: "fixed ef at its calibrated setting", color: COLORS.fixed, shape: "circle", hollow: true, tuned: false },
  budget_beam: { label: "Budget Beam", color: COLORS.bb, shape: "beam", hollow: false, tuned: false },
  one_shot: { label: "One-shot (LAET-style)", color: COLORS.oneShot, shape: "triangle", hollow: false, tuned: false },
  one_shot_staged: { label: "One-shot, staged", color: COLORS.oneShot, shape: "square", hollow: false, tuned: false },
  one_shot_cap256: { label: "One-shot, cap 256", color: COLORS.oneShot, shape: "triangle", hollow: true, tuned: true },
  one_shot_chosen: { label: "One-shot, cap per target", color: COLORS.oneShot, shape: "triangle", hollow: true, tuned: true },
  one_shot_best: { label: "One-shot, best tuned variant", color: COLORS.oneShot, shape: "hexagon", hollow: true, tuned: true },
  recall_target: { label: "Recall target (DARTH-style)", color: COLORS.recallTarget, shape: "square", hollow: false, tuned: false },
  patience: { label: "Patience", color: COLORS.patience, shape: "circle", hollow: false, tuned: false },
  oracle: { label: "Oracle (sees true recall)", color: COLORS.ink, shape: "tick", hollow: false, tuned: false },
};

/** Methods whose stop markers are on by default; the tuned one is the export's best_tuned. */
export function defaultShown(t: Target): Set<Method> {
  return new Set<Method>(["fixed_matched", "budget_beam", t.best_tuned, "oracle"]);
}

export interface PathPoint { list: number; dist: number; recall: number }

/** demo/encode.py's path: hits as change points, work as first value then increases. */
export function decodePath(path: Path, k: number): PathPoint[] {
  const out: PathPoint[] = [];
  let dist = 0;
  let h = 0;
  let next = 0;
  for (let i = 0; i < path.ndist.length; i++) {
    const list = path.from + i;
    dist += path.ndist[i];
    while (next < path.hits.length && path.hits[next][0] <= list) h = path.hits[next++][1];
    out.push({ list, dist, recall: h / k });
  }
  return out;
}

const pathCache = new WeakMap<Path, PathPoint[]>();
export function pathOf(path: Path, k: number): PathPoint[] {
  let p = pathCache.get(path);
  if (!p) pathCache.set(path, (p = decodePath(path, k)));
  return p;
}

/** Out of range: the method's half-A knob misses the target (the export's flags). */
export function outOfRange(knob: Knob | undefined): boolean {
  return !knob || knob.curve === null || !(knob.in_range && knob.reached);
}

/** The stop a method shows at a target in the export, or null with the reason. */
export function stopOf(doc: Doc, query: Query, key: string, m: Method): { stop: Stop | null; why: string } {
  const t = doc.targets[key];
  const s = query.rules[key]?.[m] ?? null;
  if (m === "oracle") return { stop: s, why: s ? "" : "no stop" };
  if (m === "fixed_matched") {
    if (!t.fixed_matched) return {stop: null, why: "No matched comparison in this export"};
    if (!t.fixed_matched.budget_beam_in_range) return { stop: null, why: "Budget Beam is out of range: nothing to match" };
    if (t.fixed_matched.list_size === null) return { stop: null, why: "no list size reaches Budget Beam's recall" };
    return { stop: s, why: "" };
  }
  const knob = t.knobs[m];
  if (!knob || knob.curve === null) return { stop: null, why: screenText(knob?.status ?? "not run") };
  if (outOfRange(knob)) {
    const range = knob.recall_range_half_a;
    const why = knob.status && knob.status !== "run" ? screenText(knob.status)
      : range ? `out of range (recall on calibration queries spans ${range[0].toFixed(3)}–${range[1].toFixed(3)})`
      : "out of range on calibration queries";
    return {stop: null, why};
  }
  return { stop: s, why: "" };
}

/** The stop a method shows in a live answer, or null with the server's reason. */
export function liveStopOf(answer: LiveAnswer, m: Method): { stop: Stop | null; why: string } {
  const r = answer.methods[m];
  if (!r) return { stop: null, why: "not run" };
  if (!r.stop) return { stop: null, why: screenText(r.status) };
  if (m !== "oracle" && m !== "fixed_matched" && !r.in_range) return { stop: r.stop, why: "out of range (its setting chosen on calibration queries misses the target)" };
  return { stop: r.stop, why: "" };
}

/** The published benchmark can cover more queries than an older replay export. */
export function benchmarkPopulation(target: Target): number | undefined {
  const row = target.recorded.rows.find(row => row.method === "budget_beam");
  return row?.sources.find(source => source.kind === "pareto" && source.found)?.n_queries;
}

export const targetLabel = (key: string | number) => Number(key).toFixed(2);
export const int = (n: number) => Math.round(n).toLocaleString("en-US");
export const times = (n: number, digits = 2) => `${n.toFixed(digits)}×`;
export const interval = (r: Ratio | undefined | null) =>
  !r ? "" : r[1] === null || r[2] === null ? "no interval" : `${intervalBound(r[1])}–${intervalBound(r[2])}`;

// Keep a bound close to parity on the recorded side of 1 after rounding.
function intervalBound(value: number): string {
  const rounded = value.toFixed(2);
  if (value === 1 || Number(rounded) !== 1) return rounded;
  let digits = 3;
  while (digits < 10 && Number(value.toFixed(digits)) === 1) digits++;
  return value.toFixed(digits);
}
export const us = (v: number) => (v < 10 ? String(Number(v.toFixed(1))) : int(v));

export function priceText(p: number): string {
  if (p === 0) return "0";
  const [m, e] = p.toExponential(2).split("e");
  return `${m}e${Number(e)}`;
}

export function capText(cap: unknown): string {
  return cap === "none" ? "no cap" : cap === null || cap === undefined ? "" : `cap ${cap}`;
}

/** The row a best tuned one-shot's record chose (its cap is in methodName). */
export function tunedDetail(t: Target, m: Method): string {
  const facts = (t.knobs[m]?.facts ?? {}) as Record<string, unknown>;
  return m === "one_shot_best" && facts.row ? String(facts.row) : "";
}

/** One name per method row everywhere: the two per-target tuned one-shots carry the cap their
 * record chose ("One-shot, cap per target (128 here)", "One-shot, best tuned variant (cap 128)"). */
export function methodName(m: Method, t?: Target | null): string {
  const label = STYLE[m].label;
  if (m !== "one_shot_chosen" && m !== "one_shot_best") return label;
  const row = t?.recorded?.rows.find(r => r.method === m);
  const facts = (t?.knobs?.[m]?.facts ?? {}) as Record<string, unknown>;
  const cap = (m === "one_shot_chosen" ? row?.chosen_cap : row?.best_cap) ?? facts.cap;
  if (cap === undefined || cap === null || cap === "") return label;
  return m === "one_shot_chosen" ? `${label} (${cap === "none" ? "no cap" : cap} here)` : `${label} (${capText(cap)})`;
}

/** Worse than matched fixed ef on this query: more distances or lower recall. */
export function lossVsMatched(s: Stop, matched: Stop | null): boolean {
  return matched !== null && (s.dist > matched.dist || s.recall < matched.recall);
}

/** Saved-data endpoints return a JSON error when they can explain a failed request. */
export async function responseReason(response: Response, fallback: string): Promise<string> {
  const body = await response.json().catch(() => null);
  for (const reason of [body?.reason, body?.error, body?.detail]) {
    if (typeof reason === "string" && reason.trim()) return reason;
  }
  return fallback;
}
