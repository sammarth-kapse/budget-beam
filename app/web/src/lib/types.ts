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
  source?: Source;
  what: string;
  status?: string;
  reason?: string;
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

export interface EmbeddingNotes {
  embedding?: {note?: string; reference_note?: string};
  embedding_note?: string;
}

export interface SectionStatus { status: string; reason?: string }
export type RecordedSections = Partial<Record<
  "authors" | "tuned_pareto" | "one_shot_best" | "k" | "holdout" | "loaded" | "tuned_counted" | "realload" | "overhead" | "ssd", SectionStatus
>>;

export interface CacheProbe {
  cache_bypassed: boolean;
  n_reads: number;
  read_ms_p50: number;
  read_ms_mean: number;
  repeat_ms_p50: number;
}

export interface StorageInfo {
  kind: string;
  note: string;
  time_label: string;
  cache_probe?: CacheProbe;
}

export interface Target {
  knobs: Record<string, Knob>;
  price: number;
  oracle: { price: number; reached_half_a: boolean };
  best_tuned: Method;
  aggregates: Record<string, Aggregate>;
  fixed_matched: FixedMatched;
  picks: Record<string, Pick | null>;
  recorded: {
    rows: RecordedRow[];
    authors: ({ rows: AuthorRow[]; what?: string } & Partial<SectionStatus>) | null;
    note: string;
    vs_rule?:
      | { status: "recorded"; rival: Method; ratio: NonNullable<Ratio>; verdict: string | null }
      | { status: "out of range" | "no record"; reason: string };
    storage_note?: string;
    embedding_note?: string;
    sections?: RecordedSections;
  };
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
  probe?: { path: CheckpointProbe | null; path_reason?: string; targets: Record<string, Partial<Record<Method, ProbeRun>>> };
}

export interface Doc {
  meta: EmbeddingNotes & {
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
    note?: string;
    storage?: StorageInfo;
    sections?: RecordedSections;
  };
  targets: Record<string, Target>;
  queries?: Query[];
  disk_check?: { what: string; summary: { text: string } };
}

export interface LiveTime { median_ms: number; p10_ms: number; p90_ms: number; runs: number }

/** Instrumented-pass timings. The SSD pass clocks whole queries only. */
export interface ProbeRun { stage: number[] | null; list: number[] | null; stage_us: number[] | null; total_us: number; p10_us: number; p90_us: number; runs: number }
export interface CheckpointProbe extends ProbeRun { stage_us: number[] }
export interface Probe {
  runs: number;
  note: string;
  path: (CheckpointProbe & { dist: number[]; hits: number[] }) | null;
  path_reason?: string;
  /** Each checkpoint timed as its own run: set when the times are not non-decreasing. */
  path_note?: string;
  storage_note?: string;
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
  storage_note?: string;
  matches_export: boolean | null;
  path: Path;
  checkpoints: Checkpoints & { ratio: (number | null)[][] | (number | null)[] };
  decisions: string;
  price: number;
  methods: Record<Method, LiveMethod>;
  probe: Probe;
}

export interface EngineInfo {
  capabilities?: {walk?: boolean; text?: {status: string; reason?: string}; custom_text?: {status: string; reason?: string}; storage?: StorageInfo};
  storage?: StorageInfo;
  note?: string;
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
  /** Task UI-3 (additive): every loaded experiment, the resident ones (loaded at start and
   * never evicted), loads waiting their turn, per-experiment info and load errors. */
  ready?: string[];
  resident?: string[];
  queued?: string[];
  infos?: Record<string, EngineInfo>;
  errors?: Record<string, string>;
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

export interface OverviewExperiment {
  id: string;
  label: string;
  rows: OverviewRow[];
  in_headline?: boolean;
  note?: string;
}

/** Budget Beam's pareto record at one curve target (task UI-3, copied by the server). */
export interface OverviewCurvePoint {
  target: number;
  status: "recorded" | "out of range" | "no record";
  time_speedup: Ratio;
  dist_speedup_vs_fixed: Ratio;
  source: Source;
}
export interface OverviewCurve { id: string; label: string; in_headline: boolean; points: OverviewCurvePoint[] }
export interface Overview {
  note: string;
  targets: number[];
  experiments: OverviewExperiment[];
  separate?: OverviewExperiment[];
  separate_note?: string;
  curve_targets?: number[];
  curves?: OverviewCurve[];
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
  meta: EmbeddingNotes & {
    experiment: string;
    note?: string;
    sections?: RecordedSections;
    method_notes?: {fixed_matched?: string};
    query_text?: {reason?: string};
    groups: Record<GroupId, {rule: string}>;
  };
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
  meta?: {storage_note?: string};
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
