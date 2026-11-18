# E8: ablations of Budget Beam, offline on half A

Task E8. Each row is Budget Beam v1 (the default configuration) with one thing changed,
or a one-shot rival under the same change. The step is `ablate`
(`python/budget_beam/experiments/ablate.py`, rows in `ablate_rows.py`, grid rows in
`ablate_grids.py`, recall floors in `ablate_floor.py`), under the rules of the
`variants` step (`docs/V2.md`, `docs/DECISIONS.md` rows 47, 53 and 58). Task IMP-A added the `bound` and `price`
families and the `depth` records (`ablate_bounds.py`, `ablate_depth.py`) and a row
filter (`ablate_filter.py`). This file says what each row is and how the table is printed. It holds no numbers; those live in the
records.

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
- **No default cache or record is written.** New traces (grid rows) go to
  `$BUDGET_BEAM_DATA/<exp>/ablate/`, records to `results/<exp>/ablate/<row>/<target>.json`,
  the seed spread to `results/<exp>/ablate/seed_spread/<target>.json`, the depth records
  to `results/<exp>/ablate/depth/<target>.json`, the check to
  `results/<exp>/ablate/checks/variants_match.json` (with the row filter:
  `checks/filter_v1_match.json`), and the table to `results/<exp>/ablate/table.txt`.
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
- **Seed spread** (`seed_spread/<target>.json`): over seeds 0 to 4, the smallest, largest
  and mean of one_shot's distances over v1's at the target, and of one_shot_cap256's over
  v1's, the same seed on both sides (point estimates; `*_per_seed` keeps each). Where a
  rival or v1 does not reach the target at some seed, that rival's spread is "out of range"
  (`*_in_range` false, no statistics).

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
python -m budget_beam.cli configs/<exp>.yaml --steps ablate
```

The step prints the table and writes it to `results/<exp>/ablate/table.txt`.

To run only some rows, keeping every other record as it is (task IMP-A):

```bash
python -m budget_beam.cli configs/<exp>.yaml --steps ablate \
    --ablate-rows bb_exact bb_done price_need_m50 price_need_p50 depth
```

`--ablate-rows` takes any row but v1, and `depth`. v1 is still read, because every row
is paired with it, and must equal its committed records in every field but the commit,
date and machine (`checks/filter_v1_match.json`); otherwise, or if `results/<exp>/ablate/v1/`
has uncommitted changes, the step stops before it writes anything. Only the named rows,
the depth records and that check are written; `table.txt` is printed from every record on
disk. The variants check and the seed spread run only in the whole step. To print it
again from the records on disk, timing and fitting nothing:

```bash
PYTHONPATH=python python scripts/ablate_table.py msmarco1m
```

Experiments: `gist1m`, `msmarco1m`, `msmarco1m_nsg`, `msmarco1m_vamana`. The first run
on each traces the grid rows (training queries and half A, twice); later runs reuse those
traces.

## Where these rows are weaker

- Offline and counted only: no row is timed, so model calls and the staged search's cost
  per distance are not in these numbers.
- Half A only, and the knob is swept on the same queries it is read on (as in `diagnose`
  and `variants`); the intervals resample half-A queries, not training queries, so they do
  not include the variance of refitting a model (the seed rows show part of it).
- The grid rows change the grid, the horizons and the model together; they do not say
  which of the three matters.
- The bound rows see the future: they are ceilings for a rule that could tell a finished
  query, never results. They keep v1's scores, so they do not bound a better gain model
  that would also continue on unfinished queries differently.
- The price rows try two values of a, chosen before any record, on one signal (the need
  model at the first checkpoint); they say nothing about other per-query prices.
- Depth has point estimates only, no intervals, and groups are fixed by the oracle at
  one price; a rule's value in a group is a mix of two ladder points, not a single knob.
  The group of 9 to 18 checkpoints can be small (its share of queries is in every
  record).
