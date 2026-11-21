import { METHODS, type Identity, type Method } from "./types";
import { STYLE } from "./data";
import { screenText } from "./wording";

export interface Point {x: number; y: number}
export interface Expansion {
  step: number; node: number; discovered_by: number | null; dist_so_far: number; hits_so_far: number;
}
export interface WalkRun {
  method: Method; status: string; expansions: Expansion[] | null;
  start: {entry: number; dist: number; hits: number};
  topk: {hits: number; list: {id: number; within_kth: boolean}[]};
}
export interface Walk {
  schema: string; experiment: string; target: number; identity: Identity; methods_requested: Method[];
  methods: Partial<Record<Method, WalkRun>>; nodes: (Point & {id: number})[]; query: Point;
  projection: {label: string}; k: number;
}

export function walkReason(reason: string) {
  return screenText(reason.replace(/\b\w+\b/g, word => METHODS.includes(word as Method) ? STYLE[word as Method].label : word));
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
  }
  return walk;
}
