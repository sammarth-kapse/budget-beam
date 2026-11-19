// The shape of $BUDGET_BEAM_DATA/demo/<exp>.json (demo/export.py). Only what the screen reads.

export type Ratio = [number, number | null, number | null] | null;

export interface Knob {
  knob: number;
  in_range: boolean;
  reached: boolean;
  recall_range_half_a: [number, number];
}

export interface Aggregate {
  recall_mean: number;
  dist_mean: number;
  model_calls_mean?: number;
}

export interface FixedMatched {
  label: string;
  rule: string;
  list_size: number | null;
  status: "matched" | "unreachable";
  budget_beam_in_range: boolean;
  budget_beam_recall_mean: number;
  max_recall_mean: number;
  max_at_list: number;
  recall_mean?: number;
  aggregates?: Aggregate;
  dist_ratio_over?: Record<string, Ratio>;
  losses?: number;
}

export interface Pick {
  position: number;
  test_index: number;
  rule: string;
  pool: number;
}

export interface Recorded {
  path: string;
  git_sha?: string;
  committed_in?: string | null;
  uncommitted?: boolean;
  git_dirty?: boolean;
  target_in_range?: boolean;
  against_in_range?: boolean;
  n_queries?: number;
  date?: string;
  label?: string;
  tuned?: boolean;
  rival?: string;
  ratio?: Ratio;
  verdict?: string | null;
  baseline?: string;
  time_speedup?: Ratio;
  time_speedup_vs_plain?: Record<string, Ratio>;
  vs_each_rule?: Record<string, Ratio>;
  verdicts?: Record<string, Record<string, string | null>>;
  status?: string;
  chosen_cap?: number;
  best_row?: string;
  best_cap?: number;
  best_status?: string;
}

export interface Target {
  knobs: Record<string, Knob>;
  price: number;
  oracle: { price: number; reached_half_a: boolean };
  aggregates: Record<string, Aggregate>;
  fixed_matched: FixedMatched;
  picks: Record<string, Pick | null>;
  recorded: Record<string, Recorded>;
}

export interface Stop {
  stop: number;
  dist: number;
  exp: number;
  recall: number;
  calls?: number;
  loss_vs_matched?: boolean | null;
}

export interface Query {
  position: number;
  test_index: number;
  path: { from: number; to: number; hits: [number, number][]; ndist: number[]; nexp: number[] };
  checkpoints: { dist: number[]; hits: number[]; best: (number | null)[] };
  rules: Record<string, Record<string, Stop | null>>;
  oracle: Record<string, Stop>;
  decisions: Record<string, string>;
}

export interface Doc {
  meta: {
    experiment: string;
    dataset: { name: string };
    graph: { kind: string; [key: string]: unknown };
    n_base: number;
    dim: number;
    k: number;
    grid: number[];
    targets: number[];
    n: number;
    seed: number;
    git_sha: string;
    git_dirty: boolean;
    statement: string;
  };
  targets: Record<string, Target>;
  queries: Query[];
}

export type PickName = "typical_matched" | "hard_median" | "loss_matched" | "easy" | "random";
