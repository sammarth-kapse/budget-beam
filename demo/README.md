# Demo screen (tasks D1, D2)

One JSON per experiment feeds the talk's demo screen (slide 4): one query's search
path, where fixed ef (matched in recall) and Budget Beam stop on it, Budget Beam's
decision at each checkpoint, and a scatter of held-out queries. The screen
(`demo/web`, served by `demo/serve.py`) draws only from that JSON. A matplotlib
fallback draws a static version from the JSON alone.

## Commands

```
export BUDGET_BEAM_DATA=/path/to/data          # the folder with the experiment caches
# 1. rebuild the exports (counted, nothing timed; never during a quiet run)
PYTHONPATH=python python -m demo.export --exp msmarco1m --n 500 --seed 0
PYTHONPATH=python python -m demo.export --exp gist1m --n 500 --seed 0
# 2. build the web app (Node 18+; npm ci needs the network once, the app never does)
(cd demo/web && npm ci && npm run build)
# 3. serve it on http://127.0.0.1:8765 (built app + $BUDGET_BEAM_DATA/demo/*.json only)
python demo/serve.py
# tests: export (Python) and screen (Playwright, uses the installed Google Chrome;
# PW_CHANNEL=chromium after `npx playwright install chromium` to use Playwright's)
PYTHONPATH=python python -m pytest demo/tests -q
(cd demo/web && npm run build && npx playwright test)
# fallback figure, needs matplotlib (demo/requirements.txt)
python -m demo.fallback --exp msmarco1m --target 0.95
```

The Playwright run starts `demo/serve.py` itself, reads the real exports, and saves
screenshots of T, H and L at 0.95 on msmarco1m (1920 x 1080) to
`$BUDGET_BEAM_DATA/demo/shots/msmarco1m_0.95_{typical,hard_median,loss}.png`.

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
  - `fixed_matched` (D2): fixed ef matched to Budget Beam's recall on these
    queries (sampling only, as pareto places ladder points by half B's recall).
    `list_size` L_m is the smallest integer list size from k to 1024 whose mean
    tie-aware recall over the n queries is at least Budget Beam's over the same
    queries, compared as total hits (`demo/matched.py`); the recall at L_m and at
    L_m - 1, its `aggregates`, the paired ratio of its distances over each rule's
    (`dist_ratio_over`), the count of `losses` (Budget Beam needs more distances or
    reaches lower recall), `budget_beam_in_range`, and `max_recall_mean` /
    `max_at_list` when no list size reaches it (`list_size` null, status
    `unreachable`). Its stops are run through `run_rule`, so the live search is
    checked against the list curves. The half-A fixed ef stays in `knobs.fixed` and
    `rules[t].fixed`.
  - `picks`: typical, hard, loss and easy (against the half-A fixed ef, as in D1),
    and typical_matched, hard_median and loss_matched (against matched fixed ef;
    hard_median is the median, by extra distances, of the queries where Budget Beam
    stops at a larger list size than matched fixed ef), each with its rule text,
    the size of the pool it was picked from, and its position in `queries` (null
    when no query qualifies).
  - `recorded`: copied, never computed, from the committed records:
    `pareto/<t>_budget_beam.json` (with `time_speedup_vs_plain`),
    `pareto/vs_rule_<t>_seconds.json` (with every rival's ratio, `vs_each_rule`),
    `tuned/pairs/pareto/v1_vs_one_shot_cap256_<t>_seconds.json`,
    `tuned/pairs/pareto/v1_vs_any_rule_<t>_seconds.json` (every rival, tuned ones too),
    `tuned/caps_timed/v1_vs_one_shot_chosen_<t>_seconds.json` and
    `tuned/caps_timed/v1_vs_one_shot_best_<t>_seconds.json`, each with its path
    (or `"none"`), the commit it was made at and committed in, and whether the file
    has uncommitted changes. `verdicts` applies `evaluate.verdict` (the records'
    own rule) to each copied ratio of `vs_each_rule` and `time_speedup_vs_plain`.
- `queries[i]`: `test_index`; `path`, a plain search at every list size from k to
  1024 (hits as change points, distances and expansions delta-encoded;
  `demo/encode.py: decode_path`); `checkpoints`: distances, expansions and hits
  at each grid size, Budget Beam's predicted gain per distance at each horizon
  (`ratio`) and the best one (`best`), null at the last checkpoint where the
  policy is not asked; per target, `rules[t][rule]` (stop list size, distances,
  expansions, model calls, tie-aware recall; `fixed_matched` is null without a
  match, and Budget Beam's entry has `loss_vs_matched`), `oracle[t]`, and `decisions[t]`
  (`1` continue, `0` stop, `-` last checkpoint). Budget Beam's entry carries
  `work_differs`, with the list curve's work at its stop when its own measured
  work differs (none did on msmarco1m or gist1m).

## The screen (`demo/web`)

Vite + React + TypeScript, d3-scale and d3-shape, hand-built SVG, IBM Plex Sans and
Mono bundled into the build (no font or script from the network), light theme,
laid out for 1920 x 1080.

- Header: dataset, graph, k, and the target selector 0.90 to 0.99.
- Left top: the shown query's search path (a plain search at every list size;
  x = distances, log scale, one range per query for every target; y = tie-aware
  recall@10), with markers where matched fixed ef (blue circle) and Budget Beam
  (vermilion diamond) stop and the oracle's stop as a thin black dashed tick. The
  stretch between the two stops is hatched and labelled "saved N% of distances";
  where Budget Beam is worse (more distances or lower recall, `loss_vs_matched`)
  it is cross-hatched and labelled "LOSS: extra N% distances" and / or "recall lost x".
- Left bottom: the decision strip on the same x axis: one bar per checkpoint,
  height = the exported best predicted gain per distance (log scale), the price as
  a dashed line, the stop checkpoint marked, checkpoints after it faded.
- Right: every exported query, matched fixed ef's distances against Budget Beam's
  (log-log), the diagonal, the shown query ringed, losses as crosses; under it
  both mean recalls and matched fixed ef's distances over Budget Beam's on these
  queries (counted).
- Bottom: a card per rule (stop L, recall, distances, model calls, and the mean
  over all exported queries; legends live here, never on the path), then every
  line of the target's `recorded` block with its interval, verdict and commits,
  ties and losses included, or "no record". Permanent footer: "Counts on screen
  are replays of held-out queries at half-A knobs, fixed ef matched in recall. No
  time is measured live."
- Out of range: a rule whose half-A knob misses the target (`in_range`, `reached`)
  gets "out of range (max x)" in its card and no marker; matched fixed ef is shown
  only when Budget Beam is in range (on GIST1M at 0.98 and 0.99 none is).

Keys:

| Key | Shows |
| --- | --- |
| T | typical_matched (picked at the current target) |
| H | hard_median |
| L | loss_matched |
| E | easy |
| R | a uniform draw over the exported queries (seed 0, the same sequence on every load) |
| 1 to 6 | target 0.90, 0.92, 0.95, 0.97, 0.98, 0.99: the same query, markers move in 150 ms |
| O | one-shot marker (green triangle), off by default |
| G | switch between msmarco1m and gist1m, if both are exported |

A pick is made when its key is pressed, at the current target, by the rule stored
in the JSON; changing the target keeps the query so its stops can be compared.
Nothing else animates.

## Honesty rules

- **No live timing.** Nothing is timed; every number is a count. Times on the
  screen come only from `recorded`, copied from committed records of quiet runs.
- **The screen decides nothing.** Python and TypeScript never re-implement a stop:
  every stop, recall, decision code, loss flag, pick and verdict comes from the
  export; the screen decodes the path and does arithmetic for labels only.
  `demo/serve.py` serves the build and the JSON on 127.0.0.1 and runs no search,
  times nothing and calls no API. Nothing is written under `results/`.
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
- **Matched in recall on these queries.** Matched fixed ef's list size is chosen by
  the exported queries' recall (sampling only; Budget Beam's knob stays the half-A
  one), the same use of reporting queries as pareto's ladder placement. Its
  counted distance ratio is an illustration, not a reported result; the reported
  numbers are the recorded ones.
- **Picks by rule.** Each shown query is chosen by the stated rule, ties broken by
  test index, never by hand; R draws with a fixed seed.
- **Losses drawn as losses.** The loss panel and the scatter's second marker show
  every query where Budget Beam needs more distances or reaches lower recall than
  fixed ef; out-of-range targets are flagged (`in_range`, `reached`), not hidden.
- **Never during a quiet run.** The export loads a 1M-vector bundle and uses
  every core for a few seconds; do not run it while a timed step is running.
