# E8: ablations of Budget Beam, offline on half A

Task E8. Each row is Budget Beam v1 (the default configuration) with one thing changed,
or a one-shot rival under the same change. The step is `ablate`
(`python/budget_beam/experiments/ablate.py`, rows in `ablate_rows.py`, grid rows in
`ablate_grids.py`, recall floors in `ablate_floor.py`), under the rules of the
`variants` step (`docs/V2.md`, `docs/DECISIONS.md` rows 47, 53, 58 and 59). Task IMP-A added the `bound` and `price`
families and the `depth` records (`ablate_bounds.py`, `ablate_depth.py`) and a row
filter (`ablate_filter.py`). Task R1 added the `rival` family (stronger one-shot rivals,
`ablate_rival.py`) and its `rival_choice` and `boot_spread` records (`ablate_choice.py`). Task
IMP-B added the `signal` family (new inputs in the change columns, `ablate_signal.py`,
`ablate_cohesion.py`, checked against no_change by `ablate_zero.py`), the `final` family
(`ablate_final.py`) and verdicts across the four experiments (`ablate_verdicts.py`,
`scripts/ablate_table.py --verdicts`; DECISIONS 63). Task IMP-C2 added the signal row
`frontier_plus` (a wider frontier profile from a separate C++ trace of the results and
pile, `cpp/include/bb/frontier_ext.h`, `ablate_frontier.py`), its `_h1` and its one-shot
twins (DECISIONS 64). This file says what each row is and how the table is printed; its Results section (task W1)
quotes the committed records, each with its path.

## Rules

- **Half A only.** Every row is fitted on the training queries and read on half A (2,500
  test queries). Half B is never read or traced: a test poisons every half-B row of the
  test traces and checks that no record changes (`tests/test_ablate.py`). These choices
  are about the method, so they must not be made on the reporting half.
- **Nothing is timed.** Costs are counted distances. A row that saves distances here may
  still lose time to model calls or to the staged search; these rows are offline only and
  are not headline numbers (`docs/EVAL.md` rule 4).
- **One decision path.** Every stop comes from scores the C++ policies produce; Python only
  thresholds them, and for the recall floors combines two of them. Feature rows change the
  feature arrays that the forest is fitted on and that are handed to the C++ policy for
  scoring. `FeatureExtractor`, the C++ core and every default model are unchanged.
- **No default cache or record is written.** New traces (grid rows, and frontier_plus's
  `traces_ext_train.npz` and `traces_ext_half_a.npz`) go to
  `$BUDGET_BEAM_DATA/<exp>/ablate/`, records to `results/<exp>/ablate/<row>/<target>.json`,
  the seed spread to `results/<exp>/ablate/seed_spread/<target>.json`, the depth records
  to `results/<exp>/ablate/depth/<target>.json`, R1's choice and bootstrap spread to
  `results/<exp>/ablate/rival/rival_choice_<target>.json` and `boot_spread_<target>.json`,
  the check to
  `results/<exp>/ablate/checks/variants_match.json` (with the row filter:
  `checks/filter_v1_match.json`; with a signal row also `checks/signal_zero_match.json`),
  and the table to `results/<exp>/ablate/table.txt`.
- **Exhaustive.** Every row is read at exactly each of the six curve targets (0.90, 0.92,
  0.95, 0.97, 0.98, 0.99). A target outside a row's knob range on half A is
  "out of range" with no cost; a curve that misses the target in more than about 2.5% of
  bootstrap draws has "[no interval]"; the bracket (recall points to the nearest curve point
  on each side) is printed, as in the variants step.

## How a row is read

Each row's knob is swept over its whole ladder on half A (Budget Beam's 1,201 prices
ending at price 0; one_shot's offsets), and distances are read at exactly the target mean
recall by log-linear interpolation, as `pareto`, `diagnose` and `variants` do.

| Field | What it is |
| --- | --- |
| `dist_at_target` | Distances per query at exactly the target |
| `dist_speedup_vs_fixed` | Fixed ef's distances (every integer list size, from the list curves) over the row's |
| `oracle_share_dist` | (fixed − row) / (fixed − oracle) in distances; the oracle on the row's own grid for the grid rows (`oracle_grid`), which also carry `oracle_share_default_grid` |
| `vs_v1` | v1's distances over the row's, paired over half-A queries (above 1: fewer distances than v1) |
| `vs_one_shot_same_n` | Training-size rows only: one_shot_n<N>'s distances over the row's, both fitted on the same N training queries, paired |
| `vs_no_change` | Signal rows only: no_change's distances over the row's, paired like `vs_v1` (above 1: fewer distances than no_change); no_change is the zero-column signal row, checked equal to the committed no_change record |
| `model_calls_mean_at_target` | Forest evaluations per query, counted by the C++ policy along the replayed path, linear between the two curve points around the target |
| `below_80_at_target`, `recall_p5_at_target` | Share of queries below 0.8 recall and the 5th-percentile recall, read linearly between the two curve points around the target, as `pareto` reads its distribution fields |
| `bracket`, `draws_reaching_target`, `recall_range` | As in the variants step |
| fit facts | `gbdt`, `gbdt_backend`, `fit_queries`, `gain_rows`, `gain_nodes` or `need_nodes`, `grid`, `horizons`, `features_changed`, `cached_model`, and for seed rows `same_forest_as_seed0` |

Intervals are 95% bootstrap intervals over half-A queries, 1,000 draws, the same draws
as the variants step (so v1 and one_shot reproduce its records).

## The rows

v1 and one_shot come first. They are the cached default models, and must equal the
variants step's `v1` and `one_shot` records at the five targets that step reads (0.92 to
0.99): the step stops if any shared field differs and writes the comparison to
`checks/variants_match.json`. For these two rows the table also prints
`pareto_half_b_dist_speedup`, the half-B distance speedup copied from the committed
`pareto` record (`results/<exp>/pareto/<target>_budget_beam.json`, `_one_shot.json`),
labelled as such; it is read from `results/`, never recomputed, so half B stays unread by
this step.

| Family | Rows | What changes from v1 |
| --- | --- | --- |
| Horizons | `h1`, `h12`, `h124`, `h8` | The gain model is refitted on the same traces with horizons (1), (1, 2), (1, 2, 4) and (8) instead of (1, 2, 4, 8), and the policy evaluates those horizons |
| Feature groups | `no_distance`, `no_change`, `no_frontier`, `no_progress` | That group's columns are set to 0 in the arrays the gain model is fitted on and scored with |
| | `only_progress` | Every column outside the progress group is set to 0 |
| | `frozen_first` | Every feature outside the progress group is held at the query's first-checkpoint value at every later checkpoint; the progress group stays live |
| Training size | `n500`, `n1000`, `n2000`, `n5000`, `n10000` | The gain model and its work multipliers are fitted on the first N of one fixed permutation (seed 0) of the training queries |
| | `one_shot_n500` ... `one_shot_n10000` | one_shot with its need model fitted on the same N queries |
| Model size | `m10x7`, `m30x7`, `m60x15` | The gain model has 10 trees x 7 leaves, 30 x 7, 60 x 15 (v1: 30 x 15) |
| Grid | `coarse` | Checkpoints 16, 24, 40, 64, 96, 160, 256, 384, 640, 1024 with horizons (1, 2, 4); training queries and half A retraced on that grid, its own gain model |
| | `fine` | The default grid plus the rounded geometric mean of each pair of neighbouring sizes (37 checkpoints) with horizons (2, 4, 8, 16); retraced, its own gain model |
| Recall floor | `floor50`, `floor70`, `floor90` | A query may stop only at a checkpoint where v1's rule stops and the cached recall model (the one `recall_target` uses) predicts recall of at least 0.5, 0.7, 0.9; otherwise it continues, to the last checkpoint at most |
| Seeds | `seed1` ... `seed4` | The gain model refitted with that seed (the table's query subsample and the forest's seed) |
| | `one_shot_cap256` | one_shot with list sizes up to 256 (the tuned rival of `docs/DECISIONS.md` row 49), seed 0 |
| | `one_shot_seed1` ... `one_shot_seed4`, `one_shot_cap256_seed1` ... `one_shot_cap256_seed4` | The need model refitted with that seed, without and with `max_list` 256 |
| Bound (sees the future) | `bb_exact` | v1's scores and price ladder, but a query also stops at the first checkpoint whose tie-aware recall is 1; the stop is the earlier of the two |
| | `bb_done` | v1's scores and price ladder, but a query also stops at the first checkpoint after which its recall never rises up to the last checkpoint; the earlier of the two |
| Price | `price_need_m50`, `price_need_p50` | v1's cached scores, no refit; a query's price is v1's times exp(a (n - m)), a = -0.5 and +0.5, n the cached one-shot need model's prediction at the first checkpoint (log2 of the list size it predicts the query needs) and m its median over the training queries |
| Rival (task R1) | `label_final` | one_shot with its need model fitted on the first checkpoint whose recall equals the query's recall at the last checkpoint (nothing censored) |
| | `label_r90` | ... on the first checkpoint with recall >= 0.9; a query that never gets there takes label_final's value |
| | `label_cens1024` | ... on the default label with the censored value at the last list size (1024) instead of twice it |
| | `label_oracle95`, `label_oracle97` | ... on log2 of the list size where the distance-priced oracle stops (`policies.oracle_outcome`'s rule), at the highest price of diagnose's oracle grid whose mean recall over the training queries is at least 0.95 / 0.97 |
| | `q50`, `q70` | ... on the default label with quantile loss at 0.5 / 0.7 (`need_loss`, `need_quantile` in the record) |
| | `m200x31` | ... on the default label with 200 trees x 31 leaves |
| | `at32`, `at48` | one_shot predicting once at L = 32 / 48: checkpoints the default grid from that size on, training queries and half A retraced as the grid rows are, the need model fitted on those traces (default label on that grid), candidate list sizes from that size to 1024 |
| | `boot1` ... `boot5` | v1's gain model and work multipliers refitted on bootstrap resample i of the training queries (20,000 draws with replacement, NumPy's default generator seeded with i) |
| | `one_shot_boot1` ... `one_shot_boot5` | one_shot's need model (default label) refitted on the same resample |
| Signal (task IMP-B) | `mem_first` | The seven change columns hold the first checkpoint's worst_over_dk, frontier_close, d1, dk, d_mid and dk_over_d1 at every checkpoint (the seventh is 0); the gain model is refitted with v1's settings |
| | `need_feat` | ... the one-shot need model's predicted log2 need in one column: out of fold on the training queries (5 folds of one permutation, seed 0, the need model's default label and settings), the cached need model on half A |
| | `mem_need` | ... both (all seven columns) |
| | `profile` | ... from the top-k (`Traces.dists`, `Traces.ids`): d(k-1)/dk, d(k-2)/dk, d3/dk; the best rank (1..k, 0 if none) of a member that entered since the previous checkpoint; members that entered in ranks 1-5 and in ranks 6-10; checkpoints since the rank-1 member last changed |
| | `cohesion` | ... from the top-k and the graph's bottom-layer out-rows: members that are an out-neighbour of another member; ordered edges inside the top-k; members in the best member's out-row; of the members that entered since the previous checkpoint, those in the out-row of a member present at it; log1p in-degree of the best member; log1p mean in-degree of the members |
| | `<row>_h1` | Each of the five with horizons (1,) |
| | `one_shot_profile`, `one_shot_cap256_profile`, `one_shot_cohesion`, `one_shot_cap256_cohesion` | Their one-shot twins: one_shot without and with max_list 256, the need model (default label and settings) fitted on the first checkpoint's features with the same columns |
| Signal (task IMP-C2) | `frontier_plus` | ... from the results and pile at each checkpoint (`bb/frontier_ext.h`): log1p of the scored nodes outside the top-k within 5%, 20% and 50% of dk; log1p of the pile entries within 10% and 50% of dk; the list's distance at rank min(2k, L) over dk and at rank min(4k, L) over dk |
| | `frontier_plus_h1` | frontier_plus with horizons (1,) |
| | `one_shot_frontier_plus`, `one_shot_cap256_frontier_plus` | Its one-shot twins, as profile's and cohesion's |
| Final (task IMP-B) | `p_final_w1`, `p_final_w8` | A 30 x 15 forest on the 21 features, one row per (training query, checkpoint), label 1 if the query's recall never rises after that checkpoint (bb_done's rule), squared loss with weight 1 or 8 on the label-0 rows; it decides through the recall-target policy (stop once the score reaches the knob), the knob swept over 1,201 quantiles (0 to 1) of its half-A scores at every checkpoint but the last |

Feature groups (the 21 features of `cpp/include/bb/features.h`; the step fails if a
feature is in no group or in two):

| Group | Features |
| --- | --- |
| progress | stage, log2_list, log_ndist, log_nexp |
| distance | d1, dk, dk_minus_d1, dk_over_d1, d_mid, first_mean, first_min, dk_over_first_dk |
| change | dk_drop, d1_drop, overlap_prev, stable, overlap_first, since_change, stage_inserts |
| frontier | frontier_close, worst_over_dk |

Notes on the rows:

- **Grid rows** trace the training queries and half A once each, cached apart, and check
  the new half-A traces against the default list curves (a staged search paused at L has
  done exactly a plain search's work at L), as the variants step does for E4. The step also
  checks that no fixed limit on checkpoints or horizons is hit: the grid increases within
  [k, 1024], every horizon lies within [1, checkpoints − 1] (no horizon is clipped at the
  end of the grid), and the work multipliers match the grid and horizons.
- **Recall floors** reuse v1's cached gain and recall models; nothing is refitted. Their
  model calls count, at every checkpoint up to the stop, v1's horizons until one is worth
  the price (all of them where none is) and one recall-model call wherever v1's rule says
  stop. A test checks that with a floor of 0 this is the C++ count of v1 plus one call per
  early stop.
- **Seeds.** With the scikit-learn backend (used when LightGBM is not installed) the
  forest's `random_state` only draws the binning sample, which happens above 200,000 rows;
  the need model has one row per training query, so its seed rows can fit the same forest
  as seed 0. Every seed row records `gbdt_backend` and `same_forest_as_seed0`, so a seed
  that changed nothing is visible in the records rather than read as stability.
- **Bound rows** are not policies: they read the true recall of the query being searched.
  Every record of theirs has `bound: true` and `sees_future: true`, and the table prints
  "bound" as their family. bb_exact stops a query before v1 does only where the query is
  exact there, so at every price it has v1's recall per query or more, with fewer
  distances; bb_done stops no later than bb_exact. Together they bound how much of the
  gap is telling a finished query from an unfinished one (`docs/DIAGNOSIS.md` T1, T3).
  Their model calls are v1's at every checkpoint before the stop, and v1's at the stop
  only where v1's rule made it (the bound is checked first and needs no model).
- **Price rows** apply the multiplier as the C++ policy's `price_scale`, one value per
  query (`Checkpoint::price_scale`, the field load control scales at dequeue). The untimed
  batch entry points (`search_batch`, `replay_batch`, `model_call_batch`) take an
  optional per-query array; null is 1 for every query, and the timed loop and `run_query`
  are unchanged (their machine code is identical, checked with objdump). Python
  thresholds v1's C++ scores against the stage price times the query's multiplier in
  float32, as the policy computes it, and the step checks the C++ replay with that
  `price_scale` at every 40th ladder price and the last; a test checks the live loop
  too. With a = 0 the row is v1. m is computed on the training queries only. Records give
  a, m and the 10th, 50th and 90th percentile of the multiplier on half A.
- **Rival rows** are one_shot rivals, not changes to v1: each is paired with v1 like every
  row (`vs_v1`; above 1, v1 needs fewer distances). Every model is fitted inside the step
  on the training queries; the cached models and `model/train.py`'s defaults
  (`needed_log2_list`, `DEFAULT_PARAMS`) are not changed. Their records carry the label
  (`label`, `label_rule`), its censored share on the training queries (queries without
  perfect recall at L = 1024 for the default and label_cens1024 labels; 0 for the others),
  label_r90's fallback share, the oracle labels' price, training mean recall and whether
  the level was reached (else price 0), the need model's loss and quantile, and for the
  resample rows `boot_seed`, `boot_draws` and `boot_distinct_queries`. Within a resample the
  gain model's table subsample is drawn from the 20,000 drawn rows as v1's is from the
  training queries (table and forest seed 0), so the resample is the only change. The
  at<L> rows have no rule at a cap below their first list size; those candidates are kept
  in `rival_choice` with `available: false`.
- **Seed spread** (`seed_spread/<target>.json`): over seeds 0 to 4, the smallest, largest
  and mean of one_shot's distances over v1's at the target, and of one_shot_cap256's over
  v1's, the same seed on both sides (point estimates; `*_per_seed` keeps each). Where a
  rival or v1 does not reach the target at some seed, that rival's spread is "out of range"
  (`*_in_range` false, no statistics).

## Signal and final rows (task IMP-B)

- **Mechanism.** The forest's 21 inputs and the C++ policy are unchanged. A signal row
  writes its values into the seven columns of the change group, in the group's order
  (dk_drop, d1_drop, overlap_prev, stable, overlap_first, since_change, stage_inserts),
  sets the group's other columns to 0, refits the gain model on the training queries with
  v1's settings and scores half A through the C++ Budget Beam policy, as the feature rows
  do. Every record has `signal_columns`, which change column holds which value ("0":
  unused). The values exist only in the arrays these rows fit and score; no extractor
  computes them (frontier_plus's come from a separate offline trace, below), so the rows
  say whether a signal is worth building, not what serving it costs.
- **The zero row.** Before any signal row, the step builds the same path with all seven
  columns 0 (`signal_zero`, not written) and checks that its records equal the no_change
  records in every field but the row's name and description and the provenance fields:
  this run's no_change when the run has it, else the committed `ablate/no_change/` records,
  which must have no uncommitted change. Otherwise nothing is written. The check goes to
  `checks/signal_zero_match.json`, and `vs_no_change` pairs every signal row with this
  zero row over the same half-A draws.
- **First checkpoint.** For profile and cohesion "entered since the previous checkpoint"
  at the first checkpoint means every member (nothing came before), the rank-1 count is 0
  there, and no member is "present at the previous checkpoint". A member is a valid id
  (-1 never is). Ratios divide by max(dk, 1e-6), as the features do. profile needs k >= 3.
- **Out-rows.** The C++ graph views `GraphIndex.adj` in place (int32, C-contiguous, so the
  binding copies nothing), and `Searcher::expand` reads a row up to its first -1.
  `ablate_cohesion.OutRows` reads the same rows, cut at the first -1, never writes, and
  reads the bottom layer only (HNSW's upper layers are not used). None of the four graphs
  holds an id after a -1 (`out_rows_cut_after_negative`), and a test checks the cut, that
  the rows equal the stored ones, and that a search traced before and after reading them is
  the same, on HNSW, NSG and Vamana. Self-loops (240 NSG rows on MS MARCO) are not edges
  between members and do not count toward in-degree.
- **Id comparisons** (`id_comparisons_per_checkpoint_train`, `_half_a`): per checkpoint, a
  linear scan of every entry of each member's out-row against the k members, plus every
  entry of the previous members' rows against the new members; in-degrees are a per-node
  table. It is a size for a live version, not a measured cost.
- **need_feat** on training queries is out of fold, so no training query's value comes
  from a model fitted on it; on half A it is the cached need model (fitted on all training
  queries, never on half A). The value is the same at every checkpoint of a query.
- **Twins** are rivals under the same change: one_shot (and one_shot_cap256) whose need
  model sees the row's columns at the first checkpoint. The verdicts print profile's,
  cohesion's and frontier_plus's distances against their better twin beside v1's against the better of
  one_shot and one_shot_cap256.
- **frontier_plus** (task IMP-C2). "Outside the top-k" is `frontier_close`'s meaning
  (`bb/features.h`: list entries beyond the top-k plus pile entries), so at 10% it would
  be frontier_close itself; the pile counts leave out the list. L in the ranks is the
  number of entries in the list (the list size once it is full). Bands multiply dk in
  float32 and count `dist <= limit`; ratios divide by max(dk, 1e-6), as the features do.
  The values come from `frontier_ext`, a read-only function that is not part of
  `FeatureExtractor` or any serving path, called only by `trace_batch_ext`, a separate
  trace entry point (`_core.trace(..., ext=True)`; `run_query`, `trace_batch` and the
  timed loop are untouched). That trace runs run_query's trace path step for step and
  returns features, top-k ids, distances and work beside `ext` (n, S, 7), but no
  seconds. The training queries and half A are traced with it once, cached under
  `$BUDGET_BEAM_DATA/<exp>/ablate/`, and every read checks that its features, ids,
  distances and work equal the default traces bit for bit, or the row stops. Tests:
  `ext` equals a brute-force count over the scored set (rebuilt from the expansion order
  and the out-rows, with the kernel's distances) on HNSW, NSG and Vamana; it does not
  depend on the thread count; the default trace is the same with and without the option;
  a half-B poison of the test traces and of the bundle's query vectors, with the caches
  removed, changes no record (`tests/test_frontier_ext.py`).
- **p_final** is a classifier of "finished" (its score, not a probability, since the loss
  is squared error) read through the recall-target path; its comparator is v1. Records
  carry its rows, label-1 share, weight and knob range.

## Verdicts (task IMP-B)

`PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py --verdicts` reads the signal and final
rows of `gist1m`, `msmarco1m`, `msmarco1m_nsg` and `msmarco1m_vamana` (`--experiments`
changes the list) and prints per row, with the comparator `vs_no_change` (signal rows) or
`vs_v1` (final rows):

- **PASS-A**: on at least two of the four experiments, at both 0.95 and 0.97, the
  comparator's interval has its lower end above 1 and its estimate at least 1.03, and
  `vs_v1`'s lower end is above 1; and on no experiment is an interval of either wholly
  below 1 at 0.95 or 0.97.
- **EFFECT**: not PASS-A, and the comparator's interval excludes 1 in the same direction at
  both 0.95 and 0.97 on at least two experiments. Directions are counted apart (two
  experiments up, or two down; the table prints `+`, `-` or `+/-`).
- **DROP**: anything else. A missing record, or an interval with no ends, meets no
  condition.

The frontier_plus rows (task IMP-C2) are read with the same thresholds, which were not
changed. Beside each verdict (information only, no verdict uses it): at 0.90, 0.92, 0.95 and 0.97 the
row's half-A distances over the committed `rival/rival_choice_<t>.json`'s `chosen_dist_a`,
a ratio of means labelled "unpaired, vs R1's best one-shot" (below 1: the row needs fewer).
rival_choice was chosen on those same half-A queries among up to 208 candidates, so this
flatters the rival.

## Rival choice and bootstrap spread (`rival/`, task R1)

`rival_choice_<target>.json`, at each of the six curve targets: every one-shot row of the
rival family (labels, quantiles, m200x31, at32, at48, one_shot_boot1 to 5) and the
default one_shot, each at every cap of `tuned_caps.CAPS` (24 to 768 and none), is read on
half A at exactly the target by `tuned_caps`' own reading (`_summary`: log-linear
interpolation on float64 mean recalls). The record keeps every candidate's distances
(`candidates`: row, cap, available, dist_a, reaches_a, recall range) and names the one
with the fewest distances among those that reach the target (the earlier row, then the
smaller cap, on a tie). `one_shot_tuned_over_chosen` is the default one_shot at the cap
that the committed `results/<exp>/tuned/caps/choice_<target>_one_shot.json` names over
the chosen candidate, paired over half-A queries (above 1: the chosen candidate needs
fewer distances); `vs_v1` is v1's distances over the chosen candidate's, paired (as in
every row: above 1, the candidate needs fewer distances than v1). Both verdicts are the
candidate's: `vs_v1_verdict` "loss" means v1 needs fewer distances. The choice records are
read by T2's reader (clean, committed, the config being run, today's cap list), and the
default one_shot's half-A distances at that cap must equal the committed
`dist_a_at_target` to 1e-9, or the step stops before it writes anything.

`boot_spread_<target>.json`: for i = 1 to 5, one_shot_boot<i>'s distances at cap 256 and at
the committed tuned_caps cap over boot<i>'s (v1 refitted on the same resample), point
estimates read as the seed spread reads them, each value with its min and max; a value a
curve does not reach is null and that spread is `in_range: false`.

## Depth (`depth/<target>.json`, at 0.95 and 0.97)

Not policy rows. Half-A queries are grouped by the oracle's stop at the target (the
oracle at the highest price whose mean recall reaches it, as `diagnose`'s
`by_oracle_stop`): checkpoints 0, 1 to 3, 4 to 8 and 9 to 18. For fixed ef, the oracle, v1,
one_shot and one_shot_cap256, each read at exactly the target mean recall over all of
half A, a group gets its share of queries, each rule's mean distances and mean recall in
the group, and for v1, one_shot and one_shot_cap256 the captured share
(fixed − rule) / (fixed − oracle) in the group and `saving_per_query`, the group's share
of queries times (fixed − rule), which sums over the groups to the rule's whole saving.

"At exactly the target" is read as every record reads it: between the two ladder points
around the target on the cost frontier (`cost_at`). A group's value mixes those two
points' group means. Distances mix with the weight that makes the all-queries mean the
log-linear cost at the target (`dist_at_target`), and recall with the weight that makes
it the target. These are two weights (`weight_dist`, `weight_recall`, both in the record),
since a log-linear cost is not a linear mix of the two points. Where a dominated point
prices the lower side, no mix has exactly the target's recall and `recall_exact` is
false; it is judged on the float32 mean recalls `cost_at` reads, so a point whose
float64 mean sits a few 1e-9 below a target its float32 mean reaches still counts. The
step stops unless the groups' weighted means give back each rule's `dist_at_target` to
1e-9 and, where `recall_exact` holds, the target to 1e-7 (float32 resolution); the record
keeps the largest relative error. `whole` repeats every number for all of half A (group
"all" in the table), where v1's captured share is its `oracle_share_dist`.

`oracle_saves` is false in a group where the oracle spends more distances than fixed ef
(deep queries that fixed ef leaves short of their recall). There the captured share is a
ratio of two costs, not a share of a saving; read `saving_per_query` instead.

## Running it and printing the table

```bash
./.venv/bin/python -m budget_beam.cli configs/<exp>.yaml --steps ablate
```

The step prints the table and writes it to `results/<exp>/ablate/table.txt`.

To run only some rows, keeping every other record as it is (task IMP-A):

```bash
./.venv/bin/python -m budget_beam.cli configs/<exp>.yaml --steps ablate \
    --ablate-rows bb_exact bb_done price_need_m50 price_need_p50 depth
```

Task R1's rows and records (half A, counted; nothing timed):

```bash
./.venv/bin/python -m budget_beam.cli configs/<exp>.yaml --steps ablate --ablate-rows \
    label_final label_r90 label_cens1024 label_oracle95 label_oracle97 q50 q70 m200x31 \
    at32 at48 boot1 boot2 boot3 boot4 boot5 \
    one_shot_boot1 one_shot_boot2 one_shot_boot3 one_shot_boot4 one_shot_boot5 \
    rival_choice boot_spread
```

Task IMP-B's rows (half A, counted; nothing timed), then the verdicts:

```bash
./.venv/bin/python -m budget_beam.cli configs/<exp>.yaml --steps ablate --ablate-rows \
    mem_first mem_first_h1 need_feat need_feat_h1 mem_need mem_need_h1 \
    profile profile_h1 cohesion cohesion_h1 \
    one_shot_profile one_shot_cap256_profile one_shot_cohesion one_shot_cap256_cohesion \
    p_final_w1 p_final_w8
PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py --verdicts
```

Task IMP-C2's rows (half A, counted; nothing timed; the first run on an experiment traces
the training queries and half A once with the frontier values):

```bash
./.venv/bin/python -m budget_beam.cli configs/<exp>.yaml --steps ablate --ablate-rows \
    frontier_plus frontier_plus_h1 one_shot_frontier_plus one_shot_cap256_frontier_plus
PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py --verdicts
```

On an experiment with no `ablate/v1/` records (the bge-base ones, task EB2), write v1's
records first, alone (DECISIONS 73; refused where any v1 record exists), and commit them:

```bash
./.venv/bin/python -m budget_beam.cli configs/<exp>.yaml --steps ablate --ablate-rows v1
```

They are the records the whole step writes for v1, with one check beside them,
`checks/v1_first_variants_match.json` (v1 against the variants records, where there are
any). `--ablate-rows` takes any other row only without v1, and `depth`, `rival_choice` and
`boot_spread`. A
row that `rival_choice` or `boot_spread` reads but the run does not name (one_shot always)
is built for them and not written. v1 is still read, because every row
is paired with it, and must equal its committed records in every field but the commit,
date and machine (`checks/filter_v1_match.json`); otherwise, or if `results/<exp>/ablate/v1/`
has uncommitted changes, the step stops before it writes anything. Only the named rows,
the depth records and that check are written; `table.txt` is printed from every record on
disk. The variants check and the seed spread run only in the whole step. To print it
again from the records on disk, timing and fitting nothing:

```bash
PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py msmarco1m
```

Experiments: `gist1m`, `msmarco1m`, `msmarco1m_nsg`, `msmarco1m_vamana`. The first run
on each traces the grid rows (training queries and half A, twice); later runs reuse those
traces.

## Results (written Nov 22, 2026, task W1)

From the committed E8, IMP-A, IMP-B, IMP-C2 and R1 records only; the same numbers the
report prints (`report/tables/T7.md`, `report/figs/F8.pdf`, `F9.pdf`, keys in
`report/numbers.json`). All of it is half A (the 2,500 calibration queries), counted
distances, nothing timed, one seed except the seed rows. A ratio is `vs_v1` from
`results/<exp>/ablate/<row>/<t>.json` (v1's distances over the row's: below 1 the change
needs more distances than v1) at 0.95 and 0.97 on the four experiments (MS MARCO HNSW,
NSG, Vamana, GIST1M), with its 95% interval over half-A queries; "tie" means the interval
holds 1. A tie here means no effect larger than a few percent was found on these queries,
not that the part cannot help.

### What mattered

- **The frontier features.** Without them (`no_frontier`) Budget Beam needs more
  distances in 7 of 8 cells: 0.95x [0.92, 0.98] / 0.91x [0.87, 0.95] on HNSW, 0.94x
  [0.90, 0.97] / 0.95x [0.91, 1.00] on NSG, 0.98x [0.95, 0.99] / 0.94x [0.93, 0.98] on
  Vamana, 0.94x [0.92, 0.96] / 0.91x [0.89, 0.94] on GIST1M (0.95 / 0.97).
- **Re-deciding at every checkpoint.** Holding every feature but the progress group at
  its first-checkpoint value (`frozen_first`) costs 0.92x [0.90, 0.95] / 0.93x
  [0.89, 0.97] on HNSW, 0.95x [0.90, 0.98] / 0.97x [0.93, 1.02] on NSG, 0.98x
  [0.97, 1.00] / 0.98x [0.96, 1.01] on Vamana and 0.95x [0.92, 0.97] / 0.90x [0.87, 0.92]
  on GIST1M; keeping only the progress features (`only_progress`) costs 0.59x to 0.88x
  everywhere. A one-shot decision at the first checkpoint with the richer signals of
  IMP-B and IMP-C2 (the one-shot twins below) is worse still.
- **A model of at least 30 trees x 7 leaves.** `m10x7` needs more distances in 7 of 8
  cells (0.83x to 0.98x; a tie only on Vamana at 0.95).
- **Short horizons.** The longest horizon alone (`h8`) loses on HNSW (0.96x [0.93, 1.00]
  at 0.95, 0.93x [0.89, 0.97] at 0.97) and GIST1M (0.93x [0.90, 0.95], 0.95x
  [0.92, 0.98]) and ties on NSG and Vamana.
- **Enough training queries.** 500 training queries lose in 7 of 8 cells (0.86x to
  0.95x; a tie on GIST1M at 0.95). 1,000 lose at 0.95 on HNSW (0.97x [0.95, 1.00]), NSG
  (0.94x [0.91, 0.97]) and Vamana (0.97x [0.95, 1.00]) and at 0.97 on HNSW; 2,000 lose at
  0.95 on HNSW (0.98x [0.94, 1.00]) and NSG (0.94x [0.91, 0.98]); 5,000 tie everywhere;
  10,000 tie except on HNSW at 0.95 (0.98x [0.96, 1.00], `ablate/n10000/0.95.json`).
- Distance features (`no_distance`) lose in 3 of 8 cells (0.96x on HNSW at 0.97, 0.93x
  on NSG and 0.98x on Vamana at 0.95), tie elsewhere.

### What did not matter (no effect larger than a few percent)

- Horizons beyond the shortest: (1), (1, 2) and (1, 2, 4) tie v1's (1, 2, 4, 8) in every
  cell (`h1` 0.98x to 1.04x, `h12` 0.98x to 1.03x, `h124` 0.98x to 1.01x).
- The change features (`no_change`, 0.99x to 1.01x) and the progress features
  (`no_progress`, 0.99x to 1.01x): ties in every cell.
- Model size above 10 x 7: `m30x7` 0.99x to 1.01x and `m60x15` 0.99x to 1.02x, ties in
  every cell.
- Training size above about 5,000 queries (above): `n5000` ties everywhere, `n10000`
  ties except one cell.
- The checkpoint grid (`coarse` 0.98x to 1.02x, `fine` 0.99x to 1.01x), recall floors of
  0.5 and 0.7 (1.00x to 1.00x and 0.99x to 1.01x), and the model's seed (`seed1` to
  `seed4`, 0.97x to 1.02x; one loss, `seed1` on HNSW at 0.95, 0.97x [0.96, 1.00]): ties.
  A floor of 0.9 costs up to 0.76x [0.72, 0.81] (HNSW at 0.95) and is out of range on
  Vamana at 0.95.
- The five V2a changes (`results/<exp>/variants/<row>/<t>.json`, `docs/V2.md`): E1 to E5
  lie between 0.97x and 1.03x of v1 at 0.95 and 0.97, ties except a loss for E2 on HNSW
  at 0.95 and a marginal win for E4 on Vamana at 0.97.

### Bounds (IMP-A; they see the true recall, never results)

A rule that also stops a query once it is exact (`bb_exact`) or once its recall never
rises again (`bb_done`) needs 1.06x to 1.53x and 1.06x to 1.71x fewer distances than v1 at
0.95 and 0.97 (`bb_exact` 1.19x / 1.36x on HNSW, 1.20x / 1.40x on NSG, 1.06x / 1.19x on
Vamana, 1.32x / 1.53x on GIST1M; `bb_done` 1.20x / 1.41x, 1.22x / 1.52x, 1.06x / 1.20x,
1.40x / 1.71x). On half A they capture 0.68 to 0.89 of the oracle's saving against v1's 0.25 to
0.61 (`oracle_share_dist` of `ablate/{bb_exact,bb_done,v1}/<t>.json`; `report/figs/F8.pdf`
draws them beside the half-B shares): telling a finished query from an
unfinished one is where most of the remaining gap lies. Per-query prices from the need
model lose or tie everywhere (`price_need_m50` 0.86x to 0.97x, `price_need_p50` 0.83x to
0.93x at 0.95 and 0.97).

### Verdicts of IMP-B and IMP-C2 (`scripts/ablate_table.py --verdicts`)

- Every Budget Beam signal row is **DROP**: `mem_first`, `need_feat`, `mem_need`,
  `profile`, `cohesion`, `frontier_plus` and their `_h1`. `vs_no_change` lies between
  0.96x and 1.04x and every interval holds 1, except needing more distances than
  no_change in three cells (`mem_first` on HNSW at 0.95, 0.98x [0.96, 0.9999];
  `frontier_plus` on HNSW at 0.95, 0.979x [0.959, 0.996], and against v1 on NSG at 0.95,
  0.963x [0.949, 0.995]). The one cell above 1 (`frontier_plus_h1` on Vamana at 0.97,
  1.030x [1.001, 1.055]) is on one experiment and below the 1.03 threshold.
- The one-shot twins (`one_shot_profile`, `one_shot_cohesion`,
  `one_shot_frontier_plus` and their `cap256` versions) and the `p_final_w1` and
  `p_final_w8` classifiers are **EFFECT (-)**: they need more distances (twins 0.77x to
  0.94x against no_change; p_final 0.79x to 0.89x against v1 on the MS MARCO graphs,
  0.975x to 0.989x on GIST1M).
- No row is a candidate for a timed row.

### Stronger one-shot rivals (R1, `ablate/rival/rival_choice_<t>.json`)

The cheapest of 15 one-shot rivals and the default one_shot, each at every tuned_caps cap,
chosen and read on the same half-A queries (an upper estimate of the rival), needs fewer
distances than one_shot at its tuned cap by 1.00x to 1.03x on the MS MARCO graphs and
1.02x to 1.06x on GIST1M (`one_shot_tuned_over_chosen`). v1 needs fewer distances than it
at most targets but not all: `vs_v1` is 0.93x to 1.01x (0.94x [0.91, 0.97] on HNSW at
0.95, 0.94x [0.79, 0.99] on NSG at 0.95, 0.97x [0.95, 0.99] on Vamana at 0.95, 0.98x
[0.95, 0.99] on GIST1M at 0.95), with ties at 0.90 and 0.99 on HNSW, at 0.90, 0.92, 0.97 and 0.98
on NSG, and at 0.92, 0.97 and 0.99 on Vamana, and no interval on GIST1M at 0.98, so v1's counted margin over the strongest
one-shot found is 0.99x to 1.07x (point estimates), against 1.03x to 1.30x over the
default one_shot. Read once on half B and timed, this rival is level with v1 in time
(`report/tables/T5.md`).

## Where these rows are weaker

- Offline and counted only: no row is timed, so model calls and the staged search's cost
  per distance are not in these numbers.
- Half A only, and the knob is swept on the same queries it is read on (as in `diagnose`
  and `variants`); the intervals resample half-A queries, not training queries, so they do
  not include the variance of refitting a model (the seed rows show part of it).
- The grid rows change the grid, the horizons and the model together; they do not say
  which of the three matters.
- The signal rows replace the change group, so a signal is compared with no_change (the
  same model without the group), not added to v1; `vs_v1` says whether the swap beats v1.
  Their values are computed in Python from cached traces and the graph; nothing serves
  them, so a row that passes still needs an extractor, the cost of its id comparisons and
  a timed row. The thresholds of the verdicts (1.03, two of four experiments, 0.95 and
  0.97) were fixed before any record; the five signals, the twins and the two weights
  were fixed before any record too.
- frontier_plus's values are computed in C++ by the search's own results and pile, but
  only in a separate trace: no serving path computes them, so their cost (two
  selections over the list and pile walks to 50% of dk at every checkpoint; mean counts in
  `ext_count_means_half_a`) is not measured, and a row that passed would still need an
  extractor and a timed row. Its seven values, bands and ranks were fixed by the task
  before any record.
- need_feat's half-A value comes from a model fitted on all training queries while the
  training values are out of fold, so the gain model sees a slightly noisier column in
  training than on half A.
- p_final's knob ladder is placed by quantiles of half-A scores, the queries it is read on
  (as every row's knob is swept on half A); the score of its highest quantile is the
  largest score, so its most thorough knob need not send every query to the end.
- The bound rows see the future: they are ceilings for a rule that could tell a finished
  query, never results. They keep v1's scores, so they do not bound a better gain model
  that would also continue on unfinished queries differently.
- The price rows try two values of a, chosen before any record, on one signal (the need
  model at the first checkpoint); they say nothing about other per-query prices.
- The rival rows were fixed before any record (task R1) and are read on the half A they
  are compared on. `rival_choice` picks the cheapest of up to 208 candidates on those same
  queries and pairs it with the default one_shot there, so its ratio is biased upward (the
  winner of many noisy candidates); it says how strong a one-shot rival might be, and a
  candidate that wins there is a candidate for a labelled row on half B, not a result.
  The bootstrap rows resample the training queries only, 5 times: a spread over 5 refits,
  not an interval. The intervals of every other row still resample half-A queries only.
- The oracle labels use the highest price whose training mean recall reaches the level
  (the cheapest oracle there, as `diagnose` and `depth` read it); the most thorough price
  would label nearly every query at its final recall, which is label_final.
- With the scikit-learn backend (LightGBM is not installed on the Mac) the quantile rows use
  `HistGradientBoostingRegressor`'s quantile loss; LightGBM's would fit other trees.
- Depth has point estimates only, no intervals, and groups are fixed by the oracle at
  one price; a rule's value in a group is a mix of two ladder points, not a single knob.
  The group of 9 to 18 checkpoints can be small (its share of queries is in every
  record).
