# Demo screen (tasks D1, D2, D3)

Task U1 moved the screen into the app (`app/`, `app/README.md`): `demo/web` is now
`app/web` and `demo/serve.py` is `app/server` (FastAPI, `./.venv/bin/python -m app.server`, port 8770).
The demo's left half is the app's Results page (fixed, from the export) and a new Live
search page; the right half is on Results. The export, the live search and their checks
below stay in this folder and are imported by the server. Sections below that name
`demo/serve.py` or `demo/web` describe the D3 screen; the commands now are:

```
PYTHONPATH=python ./.venv/bin/python -m demo.export --exp msmarco1m   # unchanged
./.venv/bin/python -m app.server
./.venv/bin/python -m pytest app/tests demo/tests -q
npm --prefix app/web run e2e
```

The talk's demo screen (slide 4), laid out for 1920 x 1080. Left: one held-out query searched
live on this laptop by every method of ours. Right: recorded speedups at exactly the chosen
recall over all 2,500 held-out queries, copied from committed records of quiet runs. Nothing
on the right is measured live, and nothing live is ever placed on the right.

See [the app guide](../app/README.md#browser-tests-on-macos) before running Playwright on macOS.

## Historical D3 commands

```
export BUDGET_BEAM_DATA=/path/to/data          # the folder with the experiment caches
# 1. rebuild the exports (includes warm-cache checkpoint timings for the replay examples; run outside a quiet benchmark).
#    Run times on an M1 Pro (peak memory): msmarco1m 34 s (2.7 GB), msmarco1m_nsg 29 s
#    (2.6 GB), msmarco1m_vamana 30 s (2.9 GB), gist1m 71 s (5.1 GB); about 0.5 MB each.
PYTHONPATH=python ./.venv/bin/python -m demo.export --exp msmarco1m
PYTHONPATH=python ./.venv/bin/python -m demo.export --exp msmarco1m_nsg
PYTHONPATH=python ./.venv/bin/python -m demo.export --exp msmarco1m_vamana
PYTHONPATH=python ./.venv/bin/python -m demo.export --exp gist1m
# 2. build the web app (Node 18+; npm ci needs the network once, the app never does)
(cd demo/web && npm ci && npm run build)
# 3. serve it with the live search on http://127.0.0.1:8765 (loads msmarco1m at start;
#    --no-live serves the build and the exports only)
./.venv/bin/python demo/serve.py
# tests: export and server (Python, synthetic data), then the screen (Playwright, uses the
# installed Google Chrome; PW_CHANNEL=chromium after `npx playwright install chromium`)
PYTHONPATH=python ./.venv/bin/python -m pytest demo/tests -q
(cd demo/web && npm run build && npx playwright test)
# fallback figure, needs matplotlib (demo/requirements.txt)
PYTHONPATH=python ./.venv/bin/python -m demo.fallback --exp msmarco1m --target 0.95
```

The Playwright run starts `demo/serve.py` itself (or reuses one on port 8765), reads the
real exports and the real caches, and saves screenshots at 1920 x 1080 to
`$BUDGET_BEAM_DATA/demo/shots/`: `msmarco1m_0.95_{all,typical,hard,loss}.png` and
`gist1m_0.97_typical.png`. It loads three experiments in turn (about a minute and a half).

The export and the server need the experiment's `offline` caches (bundle, graph, traces
with list curves, models) and refuse to start if one is missing: they never build or write
a cache. The export writes `$BUDGET_BEAM_DATA/demo/<exp>.json` and nothing else; the server
writes nothing. Both run from the repository root (they change to it), since the tuned
rivals' records are read from `results/`. `graph_import` experiments and configs with
`budget_beam:` overrides are refused.

## Methods

Every method of ours, each at its knob calibrated on half A for the target (`calibrate`,
the inner-margin procedure of every calibrated step): fixed ef at its half-A knob, fixed ef
matched to Budget Beam's recall on all half-B queries, Budget Beam, one_shot,
one_shot_staged, recall_target, patience, one_shot_cap256, one_shot at the cap the
committed tuned_caps record chose for the target, one_shot_best (the committed tuned/best
rule refitted by T1d's code, default-grid rules only; at32 / at48 rules are "not run live"),
and the oracle (it sees the true recall: a bound, not a rule; live, it is a plain search to
the stop it picks, checked to do the staged trace's work). The specs, the per-target rows and
the rivals' rules are the holdout step's (`holdout.row_table`, `holdout_inputs.read_rivals`),
in `demo/methods.py`; nothing is chosen here.

## What the JSON holds (`demo/export.py`)

- `meta`: experiment, dataset, graph, N, dim, k, grid, horizons, commit and dirty flag,
  config and digest, the half the queries come from (`half_b`, all of it), the content check
  against training and half-A queries, the caches read, `random` (seed 0 and its 12 draws
  over all half-B queries), `best_tuned_rule` and `rivals_error` (why the tuned rivals were
  not read, null when they were).
- `targets["0.9" ... "0.99"]`:
  - `knobs`: per method its spec (`curve`), status, half-A knob, margin, `reached`,
    `in_range` and half-A recall range, and the facts of its committed choice record.
  - `oracle`: the oracle's price in distances; `best_tuned`: the tuned one-shot the screen
    marks by default (one_shot_best where it runs, else one_shot at its half-A cap, else
    one_shot_cap256).
  - `aggregates` per method over all half-B queries (`evaluate.summarize`, model calls).
  - `fixed_matched`: the smallest integer list size whose mean tie-aware recall over all
    half-B queries is at least Budget Beam's over the same queries (`demo/matched.py`;
    sampling only, as pareto places ladder points by half B's recall), with its paired
    distance ratios and its loss count. Not used where Budget Beam is out of range.
  - `picks`, each with its rule text, pool size and query (null when the pool is empty),
    over all 2,500 half-B queries, against matched fixed ef (`demo/picks.py`): `typical`
    (median distance saving), `hard` ("recall gained": Budget Beam stops after matched fixed
    ef and reaches higher recall; median by extra distances), `hard_median` (D2's rule: stops
    later, whatever the recall; kept), `loss` (more distances or lower recall; median by
    extra distances), `easy` (fewest Budget Beam distances). Lower medians, ties by test
    index. Only `easy` exists where Budget Beam is out of range.
  - `recorded` (`demo/recorded.py`), copied field by field, never recomputed, each with the
    paths, the commit it was made at, the commit it was committed in and whether git sees it
    changed:
    - one row per method: fixed, budget_beam, one_shot, one_shot_staged, recall_target,
      patience and the oracle (distances only) from `results/<exp>/pareto/<t>_<policy>.json`
      (`time_speedup` over the fastest plain search with its `baseline`,
      `dist_speedup_vs_fixed`, `target_in_range`, ...); one_shot_cap256 from
      `tuned/caps_timed/` (else `tuned/pareto/`); one_shot at its per-target cap and
      one_shot_best through `tuned/caps_timed/v1_vs_one_shot_{chosen,best}_<t>_seconds.json`,
      which name the timed row. Where it was not timed the status is kept ("not timed (cap
      512)", "not timed (grid at32)", "no cap reaches the target on half A", "not timed (T2b
      times 0.90 to 0.97 only)") with the counted ratio of `tuned/caps/` or `tuned/best/`
      (its distances over Budget Beam's on half B), labelled counted. Verdicts apply
      `evaluate.verdict`; NaN in a record is written as null.
    - `authors` (msmarco1m and gist1m; null elsewhere): DARTH, DARTH+, LAET and their
      efSearch 1024 rows ("not the authors' setting") from `results/<exp>/baselines/`:
      `dist_speedup_vs_plain` and `time_speedup_vs_plain` at their `recall_mean`, the declared
      target, and refusals as recorded.
- `queries`: only the picked queries (every target) and the random draws, each with its
  path (a plain search at every list size, `demo/encode.py`), checkpoints (work, hits,
  Budget Beam's per-horizon and best predicted gain per distance), and per target every
  method's stop, distances, expansions, recall and model calls, and Budget Beam's decision
  codes. So the screen works before the live server answers.

## The live server (`app/server`, was `demo/serve.py`; `demo/live.py`)

Binds 127.0.0.1 only, needs no network, writes nothing. It holds one experiment at a time,
loaded read-only in the background (about 15 to 17 s for an MS MARCO graph and 24 s for
GIST1M on an M1 Pro with the files in the page cache; the screen shows the progress). A
query answers in well under a second on MS MARCO and in about 1.6 s on GIST1M. Endpoints: `GET /api/experiments` (the four
experiments and the state), `POST /api/load {"experiment": ...}`, and
`GET /api/query?exp=&target=&query=` for any half-B query. For a query it traces the query
live and checks features, work, recall and list curves equal the cached traces; runs every
method with the untimed live search (`rules.run_rule`, the C++ policies) and checks its stop,
work and recall equal the replay; checks every stop, distance count, expansion count, recall,
model-call count, decision and the path equal the export's stored replay when the query is
stored; then times each method on that query with `TimedSearch.run_pass` (the timed loop of
the recorded runs), 100 runs per method, each method's runs back to back after one
discarded warm-up, the methods' order rotated per query (UI-3c), and returns the median and
p10 / p90. These are warm-cache times (the same query again) on a machine that is not quiet; the
screen labels them "live on this laptop". For the app's time axis (task U1) it also runs the
plain staged search over the whole grid and each method on the instrumented pass with a
clock at every checkpoint (`TimedSearch.run_instrumented_stages`): each rule's 30 runs back to
back after one warm-up, then each checkpoint of the path as its own run (the plain search up
to it, 30 runs after one warm-up; times kept as measured, `path_note` names any dip), checking the plain search's work at every checkpoint against the cached trace and
each method's stop against the checked search (`probe` in the answer). Any disagreement is an HTTP 422 with the reason,
never a number. Probe times stored before UI-3c have a run-order bias (a rule after the
L 1024 path ran ~1.5x slow); not shown in the app; regenerate before any use. A load whose rivals' records differ from the export's (read there, not here,
or the reverse) is refused.

## The screen (`demo/web`)

Vite + React + TypeScript, d3-scale and d3-shape, hand-built SVG, IBM Plex Sans and Mono
bundled into the build. Colours: background #FAFAF7, ink #1A1A1A, grid #D9D9D2, Budget Beam
#D55E00, fixed ef #0072B2, one-shot family #009E73 (tuned hollow), recall target #CC79A7,
patience #999999, oracle black dashed, the authors' code #56B4E9 squares. Three text sizes
(15, 18 and 24 px). Only the markers move (150 ms) on a target change.

- Top bar: the four graphs ("MS MARCO 1M · HNSW" etc.; switching loads that experiment's
  live engine, with a loading state), targets 0.90 to 0.99, Time | Distances, and an info
  popover (what is recorded and what is live, the rules, every record's path and commits).
- Left: All | Typical | Hard | Loss | Easy | Random. The path chart (x distances, log; y
  tie-aware recall@10): All overlays the four picks, one line style each, labelled at the
  line end, with each pick's letter over its Budget Beam stop; one pick draws one line, the
  hatched stretch between matched fixed ef and Budget Beam ("saved" or "Loss"), and Budget
  Beam's decision strip. Stop markers by method: matched fixed ef, Budget Beam, the best
  tuned one-shot and the oracle by default; the method column of the table toggles any
  method's markers. The table: stop list size, distances or live time (by the switch),
  recall, model calls, and losses against matched fixed ef.
- Right: "Speedup over the fastest plain search at exactly <target> recall, all 2,500
  held-out queries (recorded, quiet machine)": one row per method, dot and interval, sorted
  by the estimate, time or distances by the switch, a line at 1, Budget Beam vermilion, tuned
  rows hollow and marked "tuned", out-of-range and not-timed rows written in the row, never
  dropped. Under it the authors' code over their own plain HNSW, on MS MARCO HNSW and GIST1M
  only ("not run on this graph" elsewhere).
- Footer: "Left: one query searched live on this laptop. Right: recorded results on a quiet
  machine. Nothing on the right is measured live."

Keys: A, T, H, L, E, R pick (shown on the buttons); 1 to 6 the targets; M Time | Distances;
G the next graph; I the info popover; Esc closes it. A pick is made at the current target by
its stored rule; changing the target keeps the query so its stops can be compared.

## Honesty rules

- **The right chart shows committed records only.** Every value is copied from a record
  under `results/`, with its path and commits; nothing there is recomputed or measured.
- **Live is labelled live.** Live times are medians of repeated runs of one query on this
  laptop (warm caches, not quiet) and never appear on the right.
- **One decision code path.** No stop is re-implemented in Python or TypeScript: stops come
  from the C++ policies (live search and replay must agree, or there is no number);
  decisions threshold the C++ scores at the price, checked against the stops.
- **Half-A knobs, half-B queries.** Knobs and tuned rules come from half A and committed
  records; every shown query is a half-B query, checked by index and by content.
- **Picks by stored rule**, ties by test index; Random uses fixed seeded draws.
- **Losses drawn as losses**, out-of-range and untimed rows kept and labelled.
- **Milliseconds are never compared across codebases**: the authors' rows are ratios over
  their own plain HNSW.
- **Never during a quiet run.** The export and the live server load a 1M-vector bundle and
  use every core while loading; the live search times queries. Do not run them while a timed
  step is running.

## Query groups, ranked Live Search results and text (November 20)

Contract, payloads and review: `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md`.

```
PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp msmarco1m      # $BUDGET_BEAM_DATA/demo/groups/<exp>.json (bb.groups/1)
PYTHONPATH=python ./.venv/bin/python -m demo.text --bundle msmarco1m --device mps   # $BUDGET_BEAM_DATA/demo/text/msmarco1m.sqlite
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures                    # demo/fixtures/groups_*.json
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --live msmarco1m 0.95 2193 1624
```

`demo.groups` replays every method on all half-B queries through `export.target_runs` (live re-check on) and refuses to write if a shared number differs from the demo export. Nothing is timed; group ratios are counted distances over matched fixed ef and are descriptive, never the published equal-recall speedups. `/api/query` now also returns each method's ranked top-k from the same checked searches, the exact list and, where the verified text file exists, query and passage text; `POST /api/search` runs typed MS MARCO text (not a held-out result).

## Replay store and group time at the target (round 2, Step 1, November 20)

```
PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp msmarco1m     # adds at_target and query_text
PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp msmarco1m    # every test query, ~15 min on an M1 Pro
PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp msmarco1m --estimate 60   # times 60, writes nothing
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures
```

- `demo/replays.py` writes `$BUDGET_BEAM_DATA/demo/replays/<exp>/<test_index>.json` for every test query (the export's `queries[]` entry, made by the export's own `query_entry`, plus `meta`) and `index.json`. Probe times are 30 instrumented runs per query and block (`probe.py`'s order; before UI-3c, rounds in rotated order): warm cache, this laptop, not a recorded result. Counted fields must equal the export's stored queries. Served at `/data/replays/<exp>/<test_index>.json`.
- `demo/at_target.py` and `demo/quiet_runs.py` give every group `at_target`: each method at the operating point its committed record uses for exactly the target mean recall over all test queries, the group's mean time and distances there, and the ratio over that record's fixed ef. Inputs are the saved quiet-run timings (`pareto_timings.npz`, `tuned_timings.npz`, `tuned_caps_timed_timings.npz`) and their records. The intervals are the record's draws restricted to the group. For all test queries every estimate and interval must equal the committed record (else no file).
- Contract and real values: `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md` section R2.1.

## Walk snapshots and curated Live Search lists (round 2, November 20)

```
PYTHONPATH=python ./.venv/bin/python -m demo.curated --exp msmarco1m msmarco1m_nsg msmarco1m_vamana gist1m
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --curated msmarco1m 0.95
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --walk msmarco1m 0.95 2193
```

- `demo/walk.py` adds `snapshots` to every method's walk: its top-k at the end of each stage it completed and at its stop. Each is a fresh plain search at that stage's list size (equal to the staged search's state there), checked against the walk's work and hits and the query's traces; the final one must equal the returned top-k.
- `demo/curated.py` writes `$BUDGET_BEAM_DATA/demo/curated/<exp>.json` (`bb.curated/1`) from the groups file and the bundle's test vectors: up to 25 test queries per target and group, stratified by the group's outcome measure, near-duplicates rejected, #2193 first in Hard. Nothing is searched; served at `/data/curated/<exp>.json`.
- Contract: `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md` section R2.3.

## Real load (task B1, November 21)

```
PYTHONPATH=python ./.venv/bin/python -m demo.realload --exp msmarco1m --plan-only   # prints, writes nothing
caffeinate -i env PYTHONPATH=python ./.venv/bin/python -m demo.realload --exp msmarco1m
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --loadtest                    # demo/fixtures/loadtest_*.json
```

What it measures: real concurrent searches on the experiment's own graph, kernel and models,
test queries only, every knob from half A, the experiment opened read-only. Open loop (the main
view): Poisson arrivals at 0.5 to 1.8 of fixed ef's capacity through the recorded runs' server
(`_core.serve`, `cpp/src/server.cpp`, unchanged); latency = finish - scheduled arrival, so queue
wait counts. Closed loop (second view): 1 to 28 users, each sending its next request the moment
its answer returns (`_core.serve_closed`, `cpp/src/serve_closed.cpp`). Per run: offered rate,
achieved throughput, latency mean / p50 / p95 / p99 / p99.9 / max, service and queue wait, recall
from the returned ids (the kernel's own distances, tie-aware against exact ground truth) and its
gap to fixed ef on the same requests, and the overloaded flag. Every run is checked: stop stage,
hits and ids of every request equal the checked untimed search and the cached trace (methods
without load control), every request answered once, counts add up, never more requests in
flight than users. Output: `$BUDGET_BEAM_DATA/app/loadtest/<exp>/<run_id>/` (`run.json`, one
`requests_<n>.npz` per run; never overwritten). Pages: `demo/loadview.py`; recorded rows:
`demo/loadrec.py`; contract: `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md` section B1.

What it does not measure: no web server (requests come from a timetable or from user threads in
the same program), no network, one laptop. These runs are not committed records and never go
under `results/`; their label is "this laptop, real load; not a committed quiet-machine record".

Order of the protocol: fixed ef's capacity is measured before the adaptive knobs are matched
(the requests a load level counts depend on its rate, a fraction of that capacity; fixed ef's
capacity does not depend on any adaptive knob), then every other method's capacity at its
matched knob, then the open and closed loops. In the closed loop the counted requests depend on
the run's own speed, so no knob is matched there: its recall gap to fixed ef is reported as
measured. The closed-loop queue reads an atomic count before taking its lock (idle workers
taking the lock in a tight loop delayed a worker's own push by about 0.2 ms with 2 workers and
1 user); the open-loop server is the recorded one, unchanged.

Task B2 (November 21). The runs the page shows are `msmarco1m/20261121-104315` and
`gist1m/20261121-121844` (quiet machine, made at `c220cf1`); `GET /api/loadtest/runs` marks the
latest complete run of each experiment `default: true`. The page view (`demo/loadview.py`)
re-derives every open-loop run's overloaded flag with rule version 2 (`demo/loadrule.py`:
throughput below 0.98 of the offered rate, or the last third's mean queue wait above both twice
the first third's and the mean service time) from what `run.json` stores, keeping the stored
flag beside it (no flag of the two runs changes); marks load control's capacity `comparable:
false` (it shortens searches when the queue is long); and gives capacity ratios from the
medians with their inputs named. `demo.fixtures --loadtest` also writes the two runs' page views.

The small live load run (`POST /api/loadtest/live`, `demo/loadlive.py`) was removed on
November 21 with the page's live panel (task B3); real load runs only from the command line
(`demo.realload`, above).

## bge-base on the Results page (task UI-EB, November 25)

`msmarco1m_bgebase`, `msmarco1m_bgebase_nsg` and `msmarco1m_bgebase_vamana` (EB1, DECISIONS 71)
are Results-only. `demo/embedding.py` adds the following to their export, groups and replays:
- the embedding block (model, dimension, the bge-small sibling, "a separate run from bge-small,
  not paired: compare ratios within one embedding"; on HNSW also the Faiss-HNSW-only note of
  DECISIONS 72);
- `sections` ("not run for this embedding" and the reason wherever `results/` has no folder);
- query text, reused from msmarco1m's text file only when the row check passes.

The live engine, the Overview, Load Test and `demo.realload` never take them. Contract:
`docs/CLAUDE_TO_CODEX_UI_HANDOFF.md`, section UI-EB.

On the Mac, with the app server stopped and never during a quiet run. Run one experiment at a
time, in this order: export, then groups (which check against the export), then replays.

```
export PYTHONPATH=python
./.venv/bin/python -m demo.replays --exp msmarco1m_bgebase --estimate 60   # times 60, writes nothing
./.venv/bin/python -m demo.export  --exp msmarco1m_bgebase
./.venv/bin/python -m demo.groups  --exp msmarco1m_bgebase
caffeinate -i ./.venv/bin/python -m demo.replays --exp msmarco1m_bgebase
# then the same four lines with msmarco1m_bgebase_nsg, then msmarco1m_bgebase_vamana
./.venv/bin/python -m demo.fixtures --embedding                            # real slices replace the previews
```

Time is not measured at 768-d. As a guide, msmarco1m at 384-d took 34 s for the export and
about 15 min for the replays (0.35 s per query) on an M1 Pro. The base is twice as wide
(3.1 GB), so expect more. `--estimate 60` prints the projection for 2,500 queries; use its
number.
