import { METHODS, type Identity, type Method } from "./types";
import { STYLE } from "./data";
import { screenText } from "./wording";

export interface Point {x: number; y: number}
export interface Expansion {
  step: number; node: number; discovered_by: number | null; dist_so_far: number; hits_so_far: number;
}
type WalkHit = {id: number; within_kth: boolean};
interface WalkSnapshot {
  after_step: number; kind: "provisional" | "final"; list_size: number; hits: number; ranked: WalkHit[];
}
export interface WalkRun {
  method: Method; status: string; expansions: Expansion[] | null;
  start: {entry: number; dist: number; hits: number};
  stop?: {final_list: number} | null;
  topk: {hits: number; list: WalkHit[]};
  snapshots?: WalkSnapshot[] | null;
}
export interface Walk {
  schema: string; experiment: string; target: number; identity: Identity; methods_requested: Method[];
  methods: Partial<Record<Method, WalkRun>>; nodes: (Point & {id: number})[]; query: Point;
  projection: {label: string}; k: number;
  storage_note?: string;
}

export function walkReason(reason: string) {
  return screenText(reason.replace(/\b\w+\b/g, word => METHODS.includes(word as Method) ? STYLE[word as Method].label : word));
}

export function walkResultAt(run: WalkRun, step: number) {
  if (run.snapshots !== undefined) {
    const snapshots = run.snapshots ?? [];
    for (let i = snapshots.length - 1; i >= 0; i--) {
      if (snapshots[i].after_step <= step) return snapshots[i];
    }
    return;
  }
  if (step === run.expansions?.length) return {
    kind: "final" as const, list_size: run.stop?.final_list, hits: run.topk.hits, ranked: run.topk.list,
  };
}

/** The list size L the walk runs with at `step`: the L of the first checkpoint at or after it
 * (each checkpoint's snapshot closes its stage), so at step 0, before any expansion, the first
 * stage's L. Without snapshots, the stop's L. */
export function walkListAt(run: WalkRun, step: number): number | null {
  const at = (run.snapshots ?? []).find(snapshot => snapshot.after_step >= Math.max(step, 1));
  return at?.list_size ?? run.stop?.final_list ?? null;
}

export async function readWalk(identity: Identity, submitted: string | number, right: Method, signal: AbortSignal) {
  const {experiment, target} = identity;
  const methods = ["budget_beam", right];
  const params = new URLSearchParams({exp: experiment, target: String(target), query: String(submitted), methods: methods.join(",")});
  const response = typeof submitted === "number"
    ? await fetch(`/api/walk?${params}`, {signal})
    : await fetch("/api/walk", {signal, method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({experiment, target: String(target), text: submitted, methods})});
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(walkReason(error.error ?? `HTTP ${response.status}`));
  }
  const walk: Walk = await response.json();
  const id = walk.identity;
  if (walk.schema !== "bb.walk/1" || walk.experiment !== experiment || walk.target !== target ||
      id?.experiment !== experiment || id.target !== target || (identity.kind === "custom"
        ? id.kind !== "custom" || id.text_sha256 !== identity.text_sha256
        : id.kind !== "held_out" || id.test_index !== identity.test_index)) {
    throw new Error("The walk belongs to a different query or target, or has an unsupported format.");
  }
  if (walk.methods_requested?.length !== methods.length || Object.keys(walk.methods ?? {}).length !== methods.length || methods.some((m, i) =>
    walk.methods_requested[i] !== m || walk.methods?.[m as Method]?.method !== m)) {
    throw new Error("The walk does not contain the requested method pair.");
  }
  const pointAvailable = (p?: Point) => Number.isFinite(p?.x) && Number.isFinite(p?.y);
  if (!pointAvailable(walk.query) || !Array.isArray(walk.nodes) || !walk.nodes.every(pointAvailable) || !walk.projection?.label) {
    throw new Error("The shared projection is missing or incomplete.");
  }
  const projected = new Set(walk.nodes.map(node => node.id));
  for (const m of walk.methods_requested) {
    const run = walk.methods[m]!;
    if (run.status === "run" && (!Array.isArray(run.expansions) || !run.start || !Array.isArray(run.topk?.list))) {
      throw new Error(`The walk for ${STYLE[m].label} is incomplete.`);
    }
    if (run.status === "run" && run.topk.list.some(hit => !projected.has(hit.id) || typeof hit.within_kth !== "boolean")) {
      throw new Error(`A returned result for ${STYLE[m].label} lacks its position or true-neighbour flag.`);
    }
    if (run.status === "run" && run.snapshots !== undefined && (!Array.isArray(run.snapshots) ||
        run.snapshots.some(snapshot => !Array.isArray(snapshot.ranked) ||
          snapshot.ranked.some(hit => !projected.has(hit.id) || typeof hit.within_kth !== "boolean")))) {
      throw new Error(`A checkpoint result for ${STYLE[m].label} lacks its position or true-neighbour flag.`);
    }
  }
  return walk;
}
