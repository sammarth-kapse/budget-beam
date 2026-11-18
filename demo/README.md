# Demo screen data (task D1)

One JSON per experiment feeds the talk's demo screen: one query's search path,
where fixed ef and Budget Beam stop on it, Budget Beam's decision at each
checkpoint, and a scatter of held-out queries. A matplotlib fallback draws the
same screen from the JSON alone.

## Commands

```
export BUDGET_BEAM_DATA=/path/to/data          # the folder with the experiment caches
PYTHONPATH=python python -m demo.export --exp msmarco1m --n 500 --seed 0
PYTHONPATH=python python -m demo.export --exp gist1m --n 500 --seed 0
python -m demo.fallback --exp msmarco1m --target 0.95   # needs matplotlib (demo/requirements.txt)
PYTHONPATH=python python -m pytest demo/tests -q
```

The export needs the experiment's `offline` caches (bundle, graph, traces with
list curves, models) and refuses to start if one is missing: it never builds or
writes a cache. It writes `$BUDGET_BEAM_DATA/demo/<exp>.json` and nothing else
(about 4 MB; 5 s on msmarco1m and 10 s on gist1m on an M1 Pro, 2 GB and 4.3 GB
peak memory). The fallback writes `$BUDGET_BEAM_DATA/demo/fallback_<exp>_<t>.png`.
`graph_import` experiments and configs with `budget_beam:` overrides are refused.

## What the JSON holds

- `meta`: experiment, dataset, graph kind and parameters, N, dim, k, grid,
  horizons, commit and dirty flag, config and its SHA-256 digest, the half the
  queries come from (`half_b`), n, seed, the content check against training and
  half-A queries, the caches read, and the sentence "counted replays at half-A
  knobs; no time measured".
- `targets["0.9" ... "0.99"]`, one per curve target:
  - `knobs`: for fixed, budget_beam and one_shot, the half-A knob from
    `calibrate.py` (the offline step's inner-margin procedure), its margin,
    `reached` (a knob reached target + margin on half A), `in_range` (the target
    lies within the rule's half-A recall range) and that range; `offline_record`
    says whether the knob equals the committed `results/<exp>/offline` record's
    (0.95 and 0.97 only). `price` is Budget Beam's knob.
  - `oracle`: the oracle's price in distances, the cheapest of the offline step's
    prices reaching the target on half A.
  - `aggregates` per rule and the oracle, over the n queries: `evaluate.summarize`
    (mean recall, recall percentiles and shares, mean and p99 distances, mean
    expansions), mean model calls, fixed ef's distances over the rule's with a
    paired bootstrap interval, and `recall_gap_vs_fixed` with `matched` (within
    0.5 points, the offline step's rule).
  - `picks`: typical, hard, loss and easy, each with its rule text, the size of
    the pool it was picked from, and its position in `queries` (loss is null when
    no query qualifies).
  - `recorded`: copied, never computed, from the committed records:
    `pareto/<t>_budget_beam.json`, `pareto/vs_rule_<t>_seconds.json`,
    `tuned/pairs/pareto/v1_vs_one_shot_cap256_<t>_seconds.json`,
    `tuned/caps_timed/v1_vs_one_shot_chosen_<t>_seconds.json` and
    `tuned/caps_timed/v1_vs_one_shot_best_<t>_seconds.json`, each with its path
    (or `"none"`), the commit it was made at and committed in, and whether the file
    has uncommitted changes.
- `queries[i]`: `test_index`; `path`, a plain search at every list size from k to
  1024 (hits as change points, distances and expansions delta-encoded;
  `demo/encode.py: decode_path`); `checkpoints`: distances, expansions and hits
  at each grid size, Budget Beam's predicted gain per distance at each horizon
  (`ratio`) and the best one (`best`), null at the last checkpoint where the
  policy is not asked; per target, `rules[t][rule]` (stop list size, distances,
  expansions, model calls, tie-aware recall), `oracle[t]`, and `decisions[t]`
  (`1` continue, `0` stop, `-` last checkpoint). Budget Beam's entry carries
  `work_differs`, with the list curve's work at its stop when its own measured
  work differs (none did on msmarco1m or gist1m).

## Honesty rules

- **No live timing.** Nothing is timed; every number is a count. Times on the
  screen come only from `recorded`, copied from committed records of quiet runs.
- **One decision code path.** Stops come from the C++ policies: the untimed live
  search (`_core.search`) and the replay of the cached traces must agree on every
  stop, distance, expansion and recall, or the export stops. Per-horizon numbers
  are `_core.scores` of one-horizon Budget Beam policies, checked to give the full
  policy's score bit for bit. Decisions threshold those scores at the price, as
  `BudgetBeam.stops` does, and are checked against the stops.
- **Half-A knobs, half-B queries.** Knobs are calibrated on half A; the n queries
  are drawn from half B with the seed, and the export refuses any that is a
  training or half-A query, by index and by content.
- **Not an equal-recall result.** At frozen half-A knobs the n queries' mean
  recalls differ between rules (on msmarco1m at 0.95 Budget Beam is 0.54 points
  below fixed ef, flagged not matched), so the distance ratio over these queries
  is not a saving and is larger than the equal-recall one. The equal-recall
  numbers are the recorded ones; the figure prints both recalls and the caption
  "illustration: counted replays of held-out queries; not a reported result".
- **Picks by rule.** Each shown query is chosen by the stated rule, ties broken by
  test index, never by hand.
- **Losses drawn as losses.** The loss panel and the scatter's second marker show
  every query where Budget Beam needs more distances or reaches lower recall than
  fixed ef; out-of-range targets are flagged (`in_range`, `reached`), not hidden.
- **Never during a quiet run.** The export loads a 1M-vector bundle and uses
  every core for a few seconds; do not run it while a timed step is running.
