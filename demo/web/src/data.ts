// Reading the export. Nothing here decides a stop: stops, recalls, decisions, picks and
// recorded values are all in the JSON (or the live answer); this file decodes the path,
// names things and formats numbers.
import type { Doc, Knob, Method, Query, Ratio, Stop, Target } from "./types";

export const TARGET_KEYS = ["0.9", "0.92", "0.95", "0.97", "0.98", "0.99"] as const;
export type TargetKey = (typeof TARGET_KEYS)[number];

export const EXPERIMENTS: { id: string; label: string }[] = [
  { id: "msmarco1m", label: "MS MARCO 1M · HNSW" },
  { id: "msmarco1m_nsg", label: "MS MARCO 1M · NSG" },
  { id: "msmarco1m_vamana", label: "MS MARCO 1M · Vamana" },
  { id: "gist1m", label: "GIST1M · HNSW" },
];

export const COLORS = {
  bg: "#FAFAF7",
  ink: "#1A1A1A",
  muted: "#55554F",
  grid: "#D9D9D2",
  bb: "#D55E00",
  fixed: "#0072B2",
  oneShot: "#009E73",
  recallTarget: "#CC79A7",
  patience: "#999999",
  oracle: "#1A1A1A",
  authors: "#56B4E9",
};

export type Shape = "circle" | "diamond" | "triangle" | "square" | "tick" | "hex";

export interface MethodStyle { label: string; short: string; color: string; shape: Shape; hollow: boolean; tuned: boolean }

export const STYLE: Record<Method, MethodStyle> = {
  fixed_matched: { label: "Fixed ef, matched in recall", short: "fixed ef (matched)", color: COLORS.fixed, shape: "circle", hollow: false, tuned: false },
  fixed: { label: "Fixed ef, half-A knob", short: "fixed ef (half A)", color: COLORS.fixed, shape: "circle", hollow: true, tuned: false },
  budget_beam: { label: "Budget Beam", short: "Budget Beam", color: COLORS.bb, shape: "diamond", hollow: false, tuned: false },
  one_shot: { label: "One-shot (LAET-style)", short: "one-shot", color: COLORS.oneShot, shape: "triangle", hollow: false, tuned: false },
  one_shot_staged: { label: "One-shot, staged", short: "one-shot staged", color: COLORS.oneShot, shape: "square", hollow: false, tuned: false },
  one_shot_cap256: { label: "One-shot, cap 256", short: "one-shot cap 256", color: COLORS.oneShot, shape: "triangle", hollow: true, tuned: true },
  one_shot_chosen: { label: "One-shot, cap per target", short: "one-shot cap/target", color: COLORS.oneShot, shape: "triangle", hollow: true, tuned: true },
  one_shot_best: { label: "One-shot, R1's best", short: "one-shot best", color: COLORS.oneShot, shape: "hex", hollow: true, tuned: true },
  recall_target: { label: "Recall target (DARTH-style)", short: "recall target", color: COLORS.recallTarget, shape: "square", hollow: false, tuned: false },
  patience: { label: "Patience", short: "patience", color: COLORS.patience, shape: "circle", hollow: false, tuned: false },
  oracle: { label: "Oracle (sees true recall)", short: "oracle", color: COLORS.oracle, shape: "tick", hollow: false, tuned: false },
};

/** Methods whose stop markers are on by default; the tuned one is the export's best_tuned. */
export function defaultShown(t: Target): Set<Method> {
  return new Set<Method>(["fixed_matched", "budget_beam", t.best_tuned, "oracle"]);
}

export interface PathPoint { list: number; dist: number; recall: number }

/** demo/encode.py's path: hits as change points, work as first value then increases. */
export function decodePath(query: Query, k: number): PathPoint[] {
  const { from, hits, ndist } = query.path;
  const out: PathPoint[] = [];
  let dist = 0;
  let h = 0;
  let next = 0;
  for (let i = 0; i < ndist.length; i++) {
    const list = from + i;
    dist += ndist[i];
    while (next < hits.length && hits[next][0] <= list) h = hits[next++][1];
    out.push({ list, dist, recall: h / k });
  }
  return out;
}

const pathCache = new WeakMap<Query, PathPoint[]>();
export function pathOf(query: Query, k: number): PathPoint[] {
  let p = pathCache.get(query);
  if (!p) pathCache.set(query, (p = decodePath(query, k)));
  return p;
}

/** Out of range: the method's half-A knob misses the target (the export's flags). */
export function outOfRange(knob: Knob | undefined): boolean {
  return !knob || knob.curve === null || !(knob.in_range && knob.reached);
}

/** The stop a method shows at a target, or null with the reason. */
export function stopOf(doc: Doc, query: Query, key: string, m: Method): { stop: Stop | null; why: string } {
  const t = doc.targets[key];
  const s = query.rules[key]?.[m] ?? null;
  if (m === "oracle") return { stop: s, why: "" };
  if (m === "fixed_matched") {
    if (!t.fixed_matched.budget_beam_in_range) return { stop: null, why: "Budget Beam out of range" };
    if (t.fixed_matched.list_size === null) return { stop: null, why: `no list size reaches Budget Beam's recall` };
    return { stop: s, why: "" };
  }
  const knob = t.knobs[m];
  if (!knob || knob.curve === null) return { stop: null, why: knob?.status ?? "not run" };
  if (outOfRange(knob)) return { stop: null, why: `out of range (max ${knob.recall_range_half_a?.[1].toFixed(3)} on half A)` };
  return { stop: s, why: "" };
}

export const targetLabel = (key: string) => Number(key).toFixed(2);
export const int = (n: number) => Math.round(n).toLocaleString("en-US");

export function x(n: number, digits = 2): string {
  return `${n.toFixed(digits)}×`;
}

export function ratioText(r: Ratio | undefined): string {
  if (!r) return "–";
  const [e, lo, hi] = r;
  return lo === null || hi === null ? `${x(e)} no interval` : `${x(e)} [${lo.toFixed(2)}, ${hi.toFixed(2)}]`;
}

/** Live times in one unit per table: µs below 1 ms (whole numbers), else ms. */
export type TimeUnit = "us" | "ms";
export function unitFor(values: number[]): TimeUnit {
  return values.length && Math.max(...values) < 1 ? "us" : "ms";
}
export function ms(v: number, unit: TimeUnit = v < 1 ? "us" : "ms"): string {
  return unit === "us" ? `${Math.round(v * 1000)}` : v < 10 ? v.toFixed(2) : v.toFixed(1);
}
export const unitLabel = (u: TimeUnit) => (u === "us" ? "µs" : "ms");

export function priceText(p: number): string {
  if (p === 0) return "0";
  const [m, e] = p.toExponential(2).split("e");
  return `${m}e${Number(e)}`;
}

export function capText(cap: unknown): string {
  return cap === "none" ? "no cap" : cap === null || cap === undefined ? "–" : `cap ${cap}`;
}

/** The row label of a tuned one-shot names what its record chose (row, cap). */
export function tunedDetail(t: Target, m: Method): string {
  const knob = t.knobs[m];
  const facts = (knob?.facts ?? {}) as Record<string, unknown>;
  if (m === "one_shot_chosen") return capText(facts.cap);
  if (m === "one_shot_best") return facts.row ? `${facts.row}, ${capText(facts.cap)}` : "";
  return "";
}
