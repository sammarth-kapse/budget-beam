// Reading the export. Nothing here decides a stop: stops, recalls, decisions and picks
// are all in the JSON; this file decodes the path and formats numbers.
import type { Doc, Query, Ratio, Stop, Target } from "./types";

export const TARGET_KEYS = ["0.9", "0.92", "0.95", "0.97", "0.98", "0.99"] as const;
export type TargetKey = (typeof TARGET_KEYS)[number];

export const COLORS = {
  bg: "#FAFAF7",
  ink: "#1A1A1A",
  muted: "#5C5C57",
  grid: "#D9D9D2",
  fixed: "#0072B2",
  bb: "#D55E00",
  oneShot: "#009E73",
};

export interface PathPoint {
  list: number;
  dist: number;
  recall: number;
}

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

/** A rule is out of range at a target when its half-A knob misses it (export's flags). */
export function outOfRange(t: Target, rule: string): { out: boolean; max: number } {
  const knob = t.knobs[rule];
  return { out: !(knob.in_range && knob.reached), max: knob.recall_range_half_a[1] };
}

/** Matched fixed ef is shown only when it exists and Budget Beam itself is in range. */
export function matchedShown(t: Target): boolean {
  return t.fixed_matched.list_size !== null && t.fixed_matched.budget_beam_in_range;
}

export interface Stops {
  fixed: Stop | null;
  bb: Stop | null;
  oneShot: Stop | null;
  oracle: Stop;
}

export function stopsOf(doc: Doc, query: Query, key: string): Stops {
  const t = doc.targets[key];
  const rules = query.rules[key];
  return {
    fixed: matchedShown(t) ? rules.fixed_matched : null,
    bb: outOfRange(t, "budget_beam").out ? null : rules.budget_beam,
    oneShot: outOfRange(t, "one_shot").out ? null : rules.one_shot,
    oracle: query.oracle[key],
  };
}

export const targetLabel = (key: string) => Number(key).toFixed(2);

export const int = (n: number) => Math.round(n).toLocaleString("en-US");

export function ratioText(r: Ratio | undefined): string {
  if (!r || r[0] === null) return "out of range";
  const [e, lo, hi] = r;
  return lo === null || hi === null
    ? `${e.toFixed(3)}x [no interval]`
    : `${e.toFixed(3)}x [${lo.toFixed(3)}, ${hi.toFixed(3)}]`;
}

export function priceText(p: number): string {
  if (p === 0) return "0";
  const [m, e] = p.toExponential(2).split("e");
  return `${m}e${Number(e)}`;
}

/** Seeded draws for the R key (mulberry32): the same sequence every time the page opens. */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
