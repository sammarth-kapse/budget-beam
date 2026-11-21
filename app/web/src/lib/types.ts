// The shape of $BUDGET_BEAM_DATA/demo/<exp>.json (demo/export.py) and of the app server's
// answers (app/server, demo/live.py). Only what the app reads.

export type Ratio = [number, number | null, number | null] | null;

export const METHODS = [
  "fixed_matched", "budget_beam", "one_shot_best", "one_shot_chosen", "one_shot_cap256",
  "one_shot", "one_shot_staged", "recall_target", "patience", "fixed", "oracle",
] as const;
export type Method = (typeof METHODS)[number];

export const PICKS = ["typical", "hard", "loss", "easy"] as const;
export type PickName = (typeof PICKS)[number];
export type Selection = "all" | PickName | "random";

export interface Knob {
  curve: string | null;
  status: string;
  knob?: number;
  margin?: number;
  reached?: boolean;
  in_range?: boolean;
  recall_range_half_a?: [number, number];
  facts?: Record<string, unknown>;
}

export interface Aggregate {
  recall_mean: number;
  dist_mean: number;
  model_calls_mean?: number;
}

export interface FixedMatched {
  note?: string;
  list_size: number | null;
  budget_beam_in_range: boolean;
  budget_beam_recall_mean: number;
  max_recall_mean: number;
  recall_mean?: number;
  losses?: number;
}

export interface Pick {
  test_index: number;
  rule: string;
  pool: number;
  extra_ndist?: number;
}

export interface Source {
  path: string;
  found: boolean;
  git_sha?: string;
  committed_in?: string | null;
  uncommitted?: boolean;
  git_dirty?: boolean;
  date?: string;
  chip?: string;
  kind?: string;
  n_queries?: number;
}

export interface Measure {
  ratio: Ratio;
  verdict: string | null;
  in_range: boolean | null;
  field: string;
  baseline?: string;
}

export interface Counted {
  found: boolean;
  source: Source;
  what: string;
  ratio?: Ratio;
  verdict?: string | null;
}

export interface RecordedRow {
  method: Method;
  status: string;
  tuned?: boolean;
  time: Measure | null;
  dist: Measure | null;
  time_status?: string;
  counted?: Counted;
  sources: Source[];
  chosen_cap?: number | string | null;
  best_row?: string | null;
  best_cap?: number | string | null;
  best_grid?: string | null;
  timed_row?: string;
}

export interface AuthorRow {
  method: string;
  label: string;
  setting: string;
  status: string;
  time?: Measure;
  dist?: Measure;
  copied?: { recall_mean?: number; refused?: string | null; meets_target?: boolean };
  sources: Source[];
}

export interface Target {
  knobs: Record<string, Knob>;
  price: number;
  oracle: { price: number; reached_half_a: boolean };
  best_tuned: Method;
  aggregates: Record<string, Aggregate>;
  fixed_matched: FixedMatched;
  picks: Record<string, Pick | null>;
  recorded: { rows: RecordedRow[]; authors: { rows: AuthorRow[]; what: string } | null; note: string };
}

export interface Stop {
  stop: number;
  dist: number;
  exp: number;
  recall: number;
  calls: number;
}

export interface Path { from: number; to: number; hits: [number, number][]; ndist: number[]; nexp: number[] }

export interface Checkpoints { dist: number[]; exp: number[]; hits: number[]; best: (number | null)[] }

export interface Query {
  test_index: number;
  path: Path;
  checkpoints: Checkpoints;
  rules: Record<string, Record<Method, Stop | null>>;
  decisions: Record<string, string>;
  /** Instrumented-pass times stored when the export was made (absent in older exports). */
  probe?: { path: ProbeRun; targets: Record<string, Partial<Record<Method, ProbeRun>>> };
}

export interface Doc {
  meta: {
    experiment: string;
    path_encoding?: string;
    method_notes?: {fixed_matched?: string};
    dataset: { name: string };
    graph: { kind: string; [key: string]: unknown };
    n_base: number;
    dim: number;
    k: number;
    grid: number[];
    targets: number[];
    n: number;
    git_sha: string;
    git_dirty: boolean;
    date: string;
    best_tuned_rule: string;
    rivals_error: string | null;
    random: { seed: number; rule: string; test_indices: number[] };
    chip?: string;
    probe?: { runs: number; note: string; units: string };
  };
  targets: Record<string, Target>;
  queries: Query[];
}

export interface LiveTime { median_ms: number; p10_ms: number; p90_ms: number; runs: number }

/** Cumulative times at checkpoints from the instrumented pass (demo/live.py `_probe`). */
export interface ProbeRun { stage: number[]; list: number[]; stage_us: number[]; total_us: number; p10_us: number; p90_us: number; runs: number }
export interface Probe {
  runs: number;
  note: string;
  path: ProbeRun & { dist: number[]; hits: number[] };
  methods: Partial<Record<Method, ProbeRun>>;
}

export interface LiveMethod { note?: string; status: string; stop: Stop | null; in_range: boolean; time: LiveTime | null }

export interface LiveAnswer {
  identity: Identity;
  results: Partial<Record<Method, RankedList>>;
  result_default: Method;
  exact: {k: number; kth_distance: number; list: RankedHit[]};
  query_text: {text?: string; reason?: string};
  text: {status: string; reason?: string};

  experiment: string;
  test_index: number;
  target: number;
  runs: number;
  timing_note: string;
  matches_export: boolean | null;
  path: Path;
  checkpoints: Checkpoints & { ratio: (number | null)[][] | (number | null)[] };
  decisions: string;
  price: number;
  methods: Record<Method, LiveMethod>;
  probe: Probe;
}

export interface EngineInfo {
  capabilities?: {loadtest_live?: boolean; walk?: boolean; text?: {status: string; reason?: string}; custom_text: {status: string; reason?: string}};
  experiment: string;
  half_b: number;
  half_b_indices: number[];
  k: number;
  grid: number[];
  export: boolean;
  rivals_error: string | null;
}

export interface ServerState {
  loaded: string | null;
  loading: string | null;
  progress: string;
  error: string | null;
  load_seconds: number | null;
  experiments: { id: string; label: string }[];
  info: EngineInfo | null;
}

export type Live =
  | { kind: "pending" }
  | { kind: "ok"; answer: LiveAnswer }
  | { kind: "error"; error: string };

export interface OverviewRow {
  target: number;
  status: string;
  time_speedup?: Ratio;
  baseline?: string;
  dist_speedup_vs_fixed?: Ratio;
  vs_rule?: { rival: string; ratio: Ratio; verdict: string | null };
  sources: Source[];
}

export interface Overview {
  note: string;
  targets: number[];
  experiments: { id: string; label: string; rows: OverviewRow[] }[];
}

export type GroupId = "all" | "hard" | "more_work_or_lower_recall" | "easy" | "typical_savings" | "later_stop";
export interface GroupMetric {
  status: string;
  reason?: string;
  ratio?: number | null;
  low?: number | null;
  high?: number | null;
  recall_mean?: number | null;
  denominator_recall_mean?: number | null;
  verdict?: string;
  interval_note?: string;
}
/** One measure of a same-night pair record: the rival's cost over Budget Beam's. */
export interface PairMeasure {
  ratio: number | null;
  low: number | null;
  high: number | null;
  verdict: string | null;
  record: string;
  made_at?: string | null;
  committed_in?: string | null;
  date?: string | null;
}
export interface SameNightPair {
  direction: string;
  rival_row: string;
  n_queries?: number | null;
  time: PairMeasure;
  dist: PairMeasure;
  record: string;
  made_at?: string | null;
  committed_in?: string | null;
  date?: string | null;
}
export interface GroupRecord {
  status: string;
  reason?: string;
  source?: {record: string; step: string; made_at?: string; date?: string};
  denominator?: {method: string; record: string; what: string};
  time?: GroupMetric;
  dist?: GroupMetric;
  /** Group all, tuned one-shots only: the committed same-night pair with Budget Beam. */
  pair_vs_budget_beam?: SameNightPair | null;
  pair_vs_budget_beam_reason?: string;
}
export interface GroupStats {
  label: string;
  rule: string;
  status: "available" | "empty" | "unavailable";
  reason: string | null;
  count: number | null;
  members: number[] | null;
  replay_members: number[] | null;
  at_target?: Partial<Record<Method, GroupRecord>> | null;
  representative?: {test_index: number; in_group: boolean; rule?: string} | null;
  representative_reason?: string;
}
export interface GroupTarget {
  methods: Method[];
  in_range: Record<Method, boolean>;
  matched: {status: string; reason: string | null; note?: string; list_size: number | null};
  groups: Record<GroupId, GroupStats>;
}
export interface GroupsDoc {
  schema: "bb.groups/1";
  query_text?: Record<string, string>;
  meta: {experiment: string; note?: string; method_notes?: {fixed_matched?: string}; groups: Record<GroupId, {rule: string}>};
  targets: Record<string, GroupTarget>;
}

export interface CuratedList {
  status: GroupStats["status"];
  reason?: string | null;
  ids: number[];
  items?: {test_index: number; text?: string}[];
}
export interface CuratedDoc {
  schema: "bb.curated/1";
  experiment: string;
  targets: Record<string, {groups: Record<Exclude<GroupId, "all">, CuratedList>; all: CuratedList}>;
}

export interface RankedHit {
  rank: number;
  id: number;
  distance: number;
  within_kth?: boolean;
  in_exact_list?: boolean;
  passage?: {title: string; text: string} | null;
}
export interface RankedList {k: number; hits: number; recall: number; stop: number; list: RankedHit[]}
export type Identity = {experiment: string; target: number} & (
  {kind: "held_out"; test_index: number} | {kind: "custom"; text_sha256: string}
);
