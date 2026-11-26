# Claude → Codex: UI data handoff

November 20, 2026 (written 03:00–04:30 America/Chicago). Checkout `~/Code/budget-beam`, `main` at `b2a88b9` plus the existing uncommitted work (69 entries in `git status` before this session) plus the files below. Nothing was committed. Data `~/bb-data` (`BUDGET_BEAM_DATA`).

**Update 03:55 (Mac closeout run, `scripts/ui_backend_closeout.sh`, log `~/bb-data/demo/closeout.log`): everything below is now generated and verified on the Mac with `.venv/bin/python`.** All four groups files were regenerated with the live re-check (`checks: equal`; the three MS MARCO files are identical to the earlier previews in every data field), the verified text file exists, real Live Search fixtures are in `demo/fixtures/live_*.json`, backend tests 57 passed, core suite 520 passed / 1 skipped. Sections 0 and 4 are kept as history.

**First thing Codex can integrate:** the Results group contract (`GET /data/groups/<exp>.json`, schema `bb.groups/1`) for all four graphs. Then Live Search ranked results (section 3.6 has the real responses).

## UI-EB · bge-base on the Results page: three more experiments (November 25, 2026)

Backend only (`demo/embedding.py`, `demo/embedding_fixtures.py`, small hooks in `demo/export.py`, `groups.py`, `replays.py`, `recorded.py`, `live.py`, `realload.py`, `app/server/main.py`). **Results page only.** Schemas are unchanged (`bb.groups/1`, `bb.replay/1`, `bb.replays/1`); these experiments only add fields. The real files are **not generated yet**: build against the fixtures (UI-EB.5) until the commands of UI-EB.6 have run.

### UI-EB.1 Identity

| id | label (`wording.EMBEDDING_LABELS`) | bge-small sibling | graph |
| --- | --- | --- | --- |
| `msmarco1m_bgebase` | **MS MARCO 1M · HNSW · bge-base** | `msmarco1m` | hnsw |
| `msmarco1m_bgebase_nsg` | **MS MARCO 1M · NSG · bge-base** | `msmarco1m_nsg` | nsg |
| `msmarco1m_bgebase_vamana` | **MS MARCO 1M · Vamana · bge-base** | `msmarco1m_vamana` | vamana |

Same MS MARCO passages and queries as bge-small (row checks of EB1), embedded with BAAI/bge-base-en-v1.5 (768-d). Their own graphs, models, half-A knobs and quiet-machine records. **Not in** `/api/experiments`, `/api/load` (400, unknown experiment; `demo.live.Live` also refuses them), `/api/overview`, `/api/loadtest/*` (`demo.realload` refuses them), curated lists or walks.

### UI-EB.2 How the page pairs a graph with its embedding

- `GET /data/index.json` gains `results_only: {<exp>: {label, sibling, note}}`, one entry per bge-base export **that exists** (empty object until generated). `exports`, `groups` and `replays` list them like any other experiment (after the five).
- Pair by `sibling`: `msmarco1m_bgebase` sits with `msmarco1m`, etc. Suggested UI: an embedding switch (bge-small | bge-base) on a graph whose `results_only` entry exists, rather than three more graphs in the graph list. Your call.
- **Never put a bge-base number beside a bge-small number as a comparison.** They are separate runs on separate nights and are not paired. Compare ratios within one embedding. Milliseconds are never compared across the two.

### UI-EB.3 Fields

| Where | Field | Meaning |
| --- | --- | --- |
| export `meta`, groups `meta`, replays `index.json` and every replay `meta` | `embedding` | `{model: "BAAI/bge-base-en-v1.5", model_short: "bge-base", dim: 768, bundle, same_rows_as: "msmarco1m", label, results_only: true, sibling: {experiment, bundle, model: "BAAI/bge-small-en-v1.5", model_short: "bge-small", dim: 384}, note, graph_kind, references, reference_note?}` |
| | `embedding.note` = `meta.embedding_note` (the export's `meta.note` too; the groups file keeps its own `meta.note`) | **"a separate run from bge-small, not paired: compare ratios within one embedding"** (`wording.EMBEDDING_NOTE`). Show it on every bge-base block |
| | `embedding.reference_note` (HNSW only) | **"plain search is checked against Faiss HNSW only on this graph (hnswlib was not timed beside it, DECISIONS 72)"** (`wording.FAISS_HNSW_ONLY`). Absent on NSG and Vamana |
| export `meta`, groups `meta` | `label`, `results_only: true` | as UI-EB.1 |
| export `meta`, groups `meta`, replays `index.json` | `sections` | `{authors, tuned_pareto, holdout, k, loaded, realload, overhead, ssd}`, each either `{status: "recorded", folders}` or `{status: "not run for this embedding", reason, looked_in}`. Worked out from whether `results/` holds the folder, never assumed. **Show a not-run section as present, with its reason. Never fill it from bge-small.** |
| every replay file `meta` and `index.json` | `graph_label` | the label of UI-EB.1 (`label` there stays the timing label, "warm cache, this laptop, not a recorded result") |
| every replay file `meta` | `embedding`, `embedding_note`, `note`, `results_only` | as above (`sections` only in `index.json`) |
| export `targets[t].recorded` | `sections`, `embedding_note` | the same sections and note |
| | `authors` | `{status: "not run for this embedding", reason, looked_in, rows: []}` (the five experiments keep their authors' block, or null) |
| | `rows`, `vs_rule` | unchanged in shape. Copied from bge-base's own records (pareto, tuned/caps, tuned/caps_timed, tuned/best) |
| groups `meta.query_text` | `status: "available"` | adds `reused_from: "msmarco1m"`, `reuse` (one sentence) and `row_check` `{compared: {field: {bundle, text_file}}, failed: []}`. The text is msmarco1m's verified text file, reused only because `embedding.query_text_check` proves the query rows equal: same_rows_as, the bundle's own row check passed, the query-row digest equal three ways, corpus and source sizes, train / test counts, and the recipe except the model. Any difference means `status: "unavailable"` with `reason` and `row_check`, and no `query_text` field. On the real bundles the check passes, with nothing in `failed` (checked Nov 25). |

### UI-EB.4 Which sections have records (results/ at f6c90a5)

| Section | msmarco1m_bgebase | _nsg | _vamana |
| --- | --- | --- | --- |
| pareto (curves, vs_rule, oracle) | recorded | recorded | recorded |
| tuned/caps, tuned/caps_timed (one_shot_cap256, one_shot_chosen; T2b one_shot_best) | recorded | recorded | recorded |
| tuned/best (counted one_shot_best) | recorded | recorded | recorded |
| offline, diagnose, ablate (not shown on Results) | recorded | recorded | recorded |
| authors' code (`baselines`) | **not run** | **not run** (HNSW only) | **not run** (HNSW only) |
| tuned/pareto (V3 grid10, cap256) | **not run**. one_shot_cap256 comes from caps_timed | **not run** | **not run** |
| holdout | **not run** (no bge-base holdout file) | **not run** | **not run** |
| k (k = 1, 100) | **not run** | **not run** | **not run** |
| loaded | **not run** | **not run** | **not run** |
| real load | **not run** | **not run** | **not run** |
| overhead | **not run** | **not run** | **not run** |
| SSD | **not run** | **not run** | **not run** |

Weak spots the page must show (copied from the records, at 0.95 time over the fastest plain search unless noted):
- NSG: everything is out of range at 0.99.
- Vamana: out of range at 0.90. At 0.92 Budget Beam is 1.004x with no interval, and every other default rule is out of range.
- HNSW: one_shot beats Budget Beam at 0.99 (1.80x against 1.70x, point estimates). At 0.98 and 0.99, one_shot_cap256 is out of range and one_shot_best is not timed.

### UI-EB.5 Fixtures (`demo/fixtures/`, `PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --embedding`)

`export_msmarco1m_bgebase_0.95.json`, `export_msmarco1m_bgebase_nsg_0.95.json`, `export_msmarco1m_bgebase_vamana_0.95.json`. Until the exports exist these are **records-only previews**, made by the export's own code: `meta.embedding`, `meta.sections`, `label`, `note`, `results_only`, `meta.groups_query_text` (what the groups file's `meta.query_text` will say, without the text) and `targets["0.95"].recorded` (real values from the committed records). `meta.fixture.partial: true` and `meta.fixture.absent` list what is missing: knobs, aggregates, fixed_matched, picks, queries, groups and replays (these need the counted replays). Once `demo.export` has run, the same command writes a real slice of the export (meta and target 0.95), as the SSD fixture does. No existing fixture changed.

### UI-EB.6 Generation (on the Mac, app server stopped, never during a quiet run; order matters)

Export first (groups and replays check against it), then groups, then replays, one experiment at a time. The commands and time estimates are in `demo/README.md` ("bge-base on the Results page").

### UI-EB.7 Checks

`demo/tests/test_demo_embedding.py` (synthetic second embedding of the tests' bundle):
- the export carries the embedding and sibling, the note and the HNSW reference note;
- every section with no record says "not run for this embedding", and the authors' rows are empty;
- a folder that exists is "recorded";
- other exports gain no field;
- groups reuse text only when the row check passes, and an altered digest makes text unavailable with no `query_text`;
- the row check refuses each single difference;
- the replays index carries the embedding, and `--estimate` writes nothing;
- the live engine refuses the experiment;
- the three fixtures equal `recorded()` on the committed records;
- the five existing experiments are not embeddings, and no existing fixture has the new fields.

`app/tests/test_server.py`: `results_only` in `index.json`. The live engine, the Overview and the recorded load runs never list the three, and `/api/load` refuses them.

## K1.5 · The best-other-rule pair at every target, in the export (November 22, 2026)

Answers the K1-c question in `docs/UI_HANDOFF.md` ("where should the frontend read the 0.99 pair"). Backend only (`demo/recorded.py`); `/api/overview` is **unchanged** (its `experiments` and `separate` rows still cover the headline targets 0.95 and 0.97 only, by design).

**New field.** `GET /data/<exp>.json` → `targets[t].recorded.vs_rule`, for all five graphs and every curve target (0.90 to 0.99), copied from `results/<exp>/pareto/vs_rule_<t>_seconds.json`, never computed:

| Key | Meaning |
| --- | --- |
| `status` | `"recorded"` (a rival and a ratio), `"out of range"` (the record names no rival), `"no record"` (no record file) |
| `rival` | the best other default rule at that target (`one_shot`, `one_shot_staged`, `recall_target`, `patience`), or null |
| `ratio` | `[estimate, low, high]`: the rival's time over Budget Beam's, paired (above 1: Budget Beam is faster); `low`/`high` null when the record has no interval; null when out of range |
| `verdict` | the record's own word: `win`, `tie`, `loss`, `unknown` (no interval), or null |
| `reason` | only when not `"recorded"`: why (Budget Beam does not reach the target, copied from `pareto/<t>_budget_beam.json`'s `target_in_range`; or no other rule reaches it) |
| `source` | `{path, found, git_sha, committed_in, uncommitted, …}` of the vs_rule record |
| `what` | one sentence saying what the ratio is |

Real values on the SSD graph: 0.90 `out of range` (Budget Beam does not reach 0.90), 0.92 `out of range` (no other rule reaches 0.92), 0.95 one_shot_staged 1.03x [1.003, 1.17] win, 0.97 one_shot 1.10x [1.05, 1.17] win, 0.98 one_shot_staged 1.17x [1.08, 1.28] win, **0.99 one_shot 0.97x [0.80, 1.16] tie**. The exports of all five graphs and `demo/fixtures/export_msmarco1m_vamana_ssd_0.95.json` were regenerated; `demo/tests/test_demo_vs_rule.py` checks the field against its record for every experiment and target, the 0.99 SSD value, the fixture, the real exports when present, and that `/api/overview` still has 0.95 and 0.97 only.

**The one change Codex must make:** `SsdPairs` (`app/web/src/pages/Results.tsx`) reads the best other rule from `record.recorded.vs_rule` (the export target it already has) instead of the `/api/overview` `separate` row. Show `rival`, `ratio` and `verdict` when `status` is `"recorded"`, otherwise `status` and `reason`. Nothing else changes.

## K1 · SSD, real reads: a fifth graph for Results, Live and Overview (November 22, 2026)

Backend only (`demo/`, `app/server/`). Schemas are unchanged (`bb.groups/1`, `bb.replay/1`, `bb.replays/1`, `bb.curated/1`, `bb.walk/1`); the SSD experiment only adds fields. The Load Test page and `/api/loadtest/*` do not list it.

### K1.1 Identity and words

| | |
| --- | --- |
| id | `msmarco1m_vamana_ssd` |
| label | **MS MARCO 1M · Vamana · SSD, real reads** (`demo/wording.py: GRAPH_LABELS`) |
| note (show on every block of this graph) | **"Every node the search expands is read from the SSD file, uncached, one read at a time. Distances are computed from vectors in memory (DiskANN uses compressed codes), so this measures real disk reads on our search, not DiskANN itself."** (`wording.SSD_NOTE`) |
| time label (probes and live timings) | **"warm cache except the node file, which is read uncached from SSD, this laptop"** (`wording.SSD_TIME_LABEL`) |
| where | Results (`/data/msmarco1m_vamana_ssd.json`, `/data/groups/…`, `/data/replays/…`, `/data/curated/…`), Live (`/api/experiments` lists it fifth; `/api/load`, `/api/query`, `/api/search`, `/api/walk`), Overview (`/api/overview.separate`, below the four) |

It is the Vamana graph beside it, not a new graph: same graph, models, half-A knobs and tuned rules. Every counted field (groups, members, distances, recall, stops, decisions, paths, picks, matched fixed ef) **equals msmarco1m_vamana's exactly**; the backend checks this and writes nothing otherwise (`meta.source_check`, `meta.checks.source`, replays' `meta.source_check`). Only time differs: it comes from the SSD search.

### K1.2 Fields

| Where | Field | Meaning |
| --- | --- | --- |
| export, groups, replays index, every replay `meta` | `meta.note` (replays index: `note`) | the note above |
| export, groups, replays index | `meta.storage` (index: `storage`) | `{note, time_label, kind: "ssd", file, block, sectors_per_node, stride, file_bytes, t_read_ms (Nov 15), reused_from, real, not_real, cache_probe: {n_reads, read_ms_p50, read_ms_mean, repeat_ms_p50, cache_bypassed, device_bytes_per_read}, cache_probe_what, trace_check_equal}`; the cache probe is the one made when the file was generated |
| export, groups | `meta.rules_from` | `"msmarco1m_vamana"`: the tuned one-shot rules (caps, one_shot_best) are its committed ones, as the SSD quiet run read them |
| export, groups | `meta.sections` | `{authors, tuned_pareto, one_shot_best, k, holdout, loaded, tuned_counted}`, each `{status: "not run for this graph", reason}`. Show these sections as present and not run, with the reason; **never show Vamana's numbers there** |
| export `targets[t].recorded` | `authors` | `{status: "not run for this graph", reason, rows: []}` (the four graphs: the authors' block or null) |
| | `rows[one_shot_best]` | `status: "not run for this graph (T2b … was not run with SSD reads …)"`, `time: null`, `dist: null`, `counted: {found: false, status, reason}` |
| | `rows[one_shot_chosen]` | timed at 0.95 (cap 48) and 0.97 (cap 128) from this graph's `tuned/caps_timed`; its first source is msmarco1m_vamana's choice record (the input the SSD run used); elsewhere `status` "not timed (cap N)" or "no cap reaches the target on half A", and `counted` is "not run for this graph" (the counted half-B ratio is Vamana's record, not copied) |
| | `sections`, `storage_note` | as above |
| export probe | `queries[].probe.path` | **null**, with `path_reason` ("not probed on the SSD: the plain search over the whole grid would need a clock at every checkpoint, which the SSD session does not have") |
| | `queries[].probe.targets[t][m]` | `{stage: null, list: null, stage_us: null, stage_us_reason, total_us, p10_us, p90_us, runs, final_list, feature_us, policy_us, clock: "SsdTimedSearch.run_instrumented_pass, whole query"}`: **whole-query time only**. Show the total at the stop; draw no time axis for this graph (no per-checkpoint time exists) |
| | `meta.probe.note` | the SSD probe wording (warm cache except the node file …) |
| export | `disk_check` | the block of K1.3 |
| groups `at_target[m]` | `status: "not_run_for_this_graph"` | new status value (one_shot_best here), with `reason`; `time` and `dist` from this graph's own pareto / caps_timed timings (ratios within one run; the all-queries row equals the committed records to 1e-9, `meta.checks.at_target`) |
| live `capabilities.storage`, `experiment_info.storage`, `experiment_info.note` | | the storage block with **this load's** cache probe (made when the experiment was loaded; the load refuses with the reason if `nodes.bin` is missing, does not match the graph, or re-reads come back at page-cache speed) |
| live `/api/query`, `/api/search` | `storage_note`, `timing_note`, `probe.storage_note`, `probe.path: null`, `probe.path_reason` | timings are `SsdTimedSearch.run_pass` (the records' SSD timed loop) on this laptop; the probe is whole-query as above |
| `/api/walk` | `storage_note` | the walk itself is untimed and in RAM, identical to Vamana's |
| curated | `meta.storage_note` | the note |
| `/api/overview` | `separate: [{id, label, in_headline: false, note, rows}]`, `separate_note` | the SSD row; `experiments` stays the four graphs. **Never put it inside the headline range** |

### K1.3 disk_check block (`export.disk_check`, `demo/fixtures/disk_check_msmarco1m_vamana_ssd.json`)

Copied from `results/msmarco1m_vamana_ssd/disk_check/` (48 records, made at d97b756): `rows[]` = `{target, policy, target_in_range, measured_ms, modelled_ms, ratio (measured / modelled), modelled_cpu_ms, measured_reads, modelled_reads, implied_read_ms, t_read_ms, same_ladder, measured_record, modelled_record, modelled_git_sha, modelled_committed_in, note, source}`; `what`; `summary = {measured_over_modelled: {min, max, rows}, implied_read_ms: {min, max}, t_read_ms_nov15, speedup_difference_max_abs, speedup_difference_max_abs_budget_beam, speedup_pairs[], text}`. Real values: measured over modelled **1.106 to 1.144** (1.11 to 1.14 rounded); a read costs **0.073 to 0.075 ms** in this run against **0.065 ms** measured on Nov 15; measured speedups over fixed ef sit **0.001 to 0.037 below** the modelled ones (Budget Beam within 0.032; one row, patience at 0.99, is 0.007 above). Show `summary.text`. These are point estimates of two runs, not paired, no interval.

### K1.4 Real numbers (quiet machine, Nov 22, `results/msmarco1m_vamana_ssd/`)

| Target | Budget Beam over fixed ef (time, pareto) | over the best other rule (paired, pareto/vs_rule) | over one-shot at its tuned cap (paired, tuned/caps_timed) |
| --- | --- | --- | --- |
| 0.90 | out of range | — | no cap chosen |
| 0.92 | 1.02x, no interval | — | not timed (cap 24) |
| 0.95 | **1.28x** [1.21, 1.36] | **1.03x** [1.003, 1.17] vs one_shot_staged (verdict: win, barely) | **tie** 1.006x [0.98, 1.03] (cap 48) |
| 0.97 | **1.70x** [1.59, 1.83] | **1.10x** [1.05, 1.17] vs one_shot | **1.06x** [1.01, 1.13] (cap 128) |
| 0.98 | **1.93x** [1.75, 2.09] | **1.17x** [1.08, 1.28] vs one_shot_staged | not timed (cap 192) |
| 0.99 | **1.61x** [1.15, 2.10] | **tie** 0.97x [0.80, 1.16] vs one_shot | not timed (cap 512) |

Where it is weaker: a tie with the tuned one-shot at 0.95, a tie with the best other rule at 0.99 (one-shot cheaper in point estimate), out of range at 0.90, no interval at 0.92.

### K1.5 What the page must not claim

- Not a DiskANN reproduction (distances from full vectors in RAM, not compressed codes; one SSD, queue depth 1, no read overlap, no node cache).
- No absolute milliseconds compared between runs: fixed ef took **2.88 ms** at 0.95 in `pareto` and **3.43 ms** in the later `tuned_caps_timed` run. Only ratios within one run are compared; never put this graph's ms beside Vamana's (in-RAM) ms, nor beside another run's.
- Probes and live times are warm-cache, this laptop, never records.
- No time at each checkpoint for this graph (no time axis); never borrow Vamana's in-RAM probe for it.

### K1.6 Fixtures (`demo/fixtures/`)

`export_msmarco1m_vamana_ssd_0.95.json` (meta, disk_check, target 0.95; queries left out), `groups_msmarco1m_vamana_ssd_0.95.json`, `replay_msmarco1m_vamana_ssd_2193.json`, `live_msmarco1m_vamana_ssd_0.95_2193.json`, `disk_check_msmarco1m_vamana_ssd.json`.

### K1.7 Real-load runs as records (task R1, DECISIONS 70)

`results/msmarco1m/realload/` and `results/gist1m/realload/` hold copies of the two Nov 21 runs (run.json without the per-request npz files, and table.txt), label "this laptop, real load, engine only; quiet machine, Nov 21". **The Load Test page does not change**: it keeps reading `$BUDGET_BEAM_DATA/app/loadtest/`.

## B3 · U5 closeout: quiet run 2's gaps traced, live load run removed, default run kept (November 21, 2026)

Backend only, on `main` at `bf435e6`. Schema stays `bb.loadtest/1`. `GET /api/loadtest/recorded`, `GET /api/loadtest/runs` and `GET /api/loadtest/runs/<exp>/<run_id>` are unchanged.

### B3.1 Quiet run 2 (Nov 15): where the gaps come from

The 72 rows are `results/{msmarco1m,msmarco1m_nsg,msmarco1m_vamana,gist1m}/loaded/<load>_<policy>.json`: 18 per graph, all made at `cedd3e7` on a clean tree on Nov 15 and committed in `047b8d3`. They were written by `python/budget_beam/experiments/loaded.py::run_loaded`. That file and `python/budget_beam/server/load.py` are the same at `cedd3e7` and at `bf435e6`.

| Gap | Finding | Recoverable? |
| --- | --- | --- |
| `latency_ms_p95` (null on all 72) | **Never collected.** `run_loaded` held each seed's per-request latencies in memory only and wrote the mean, p50 and p99 (median over 3 seeds) plus `p99_spread`. No p95 was computed, and the per-request arrays were never saved. Quiet run 2 committed only the JSON records and `table.txt`. `$BUDGET_BEAM_DATA` has no npz or log from that run. The only load artifacts there are the Nov 21 real-load runs. | No |
| `overloaded` (null on all 72) | **Never collected.** The `loaded` step has no overload rule. It records no throughput, completion times or queue-wait thirds, and rule version 2 needs all of these. Inferring an overload flag from mean against service time would be a new statistic, so the value stays null. | No |
| one_shot and one_shot_chosen (empty series on all four graphs) | **Never collected.** `run_loaded` ran only `fixed`, `budget_beam` and `budget_beam+load_control` (when `load_gain > 0`). No one-shot policy was served under load that night. | No |

Exporter check: every non-provenance key of the 72 records is in `demo/loadrec.py::ROW_FIELDS`. The uncopied keys are config, machine, git, date and query split, plus `knob_calibrated_on_a`. `demo/fixtures/loadtest_recorded.json` equals a fresh `recorded(REPO)` byte for byte after `sort_keys`. Nothing was dropped during export. The exporter, fixture and "not recorded" / "not run" reasons stay as they are. Filling these gaps would need a new timed run with its own record and label. None was made.

Note: the first `GET /api/loadtest/recorded` after a server start takes about 3.3 s on this laptop: it builds the provenance of 72 files, then caches the result (about 5 ms afterwards). The page shows "Loading records…" for that time.

### B3.2 Small live load run removed

The page's live panel was removed in `bf435e6`. The live-job backend was used only by that panel, so it is gone too:

- `POST /api/loadtest/live`, `GET /api/loadtest/live/<job>` and `POST /api/loadtest/live/<job>/stop` are removed. They now fall through to `404 {"error": "no such endpoint"}`.
- `demo/loadlive.py` (job registry, runner and limits) and `demo/fixtures/loadtest_live_job_synthetic.json` (with its generator in `demo/fixtures.py`) are removed.
- `Engine` (`app/server/engine.py`) no longer has jobs, `busy()`, `Busy` or the 409 "busy: a live load run is in progress". `/api/query`, `/api/search` and `/api/walk` still take the one-query-at-a-time search lock.
- `capabilities.loadtest_live` is removed (no frontend reader). `wording.LOADTEST_LIVE` and the run view's live-only `live` and `closed_loop.reason` passthroughs are removed. Stored `run.json` files never had them.
- Kept: the real-load CLI `demo.realload` and everything it uses (`loadplan`, `loadmeasure`, `loadrule`, `quiet`, `loadview`, including its own stop flag).

### B3.3 Default stored run: contract kept

`list_runs` (`demo/loadview.py`) marks exactly one row per experiment `default: true`: the latest complete run by `started`. Running or incomplete runs are never the default, and an experiment with no complete run has none. Today: `msmarco1m/20261121-104315` and `gist1m/20261121-121844`. The selector-free page needs nothing more. It opens the default row, shows "No default run yet" when there is none, and shows the 404 reason when the default's file is missing. Covered by `test_default_run_is_the_latest_complete_per_experiment` and the Chrome test "no default and unavailable default files preserve the recorded timetable". No API change.

### B3.4 Checks

| Check | Outcome |
| --- | --- |
| `pytest app/tests demo/tests` (`BUDGET_BEAM_DATA=~/bb-data`) | 129 passed, 0 skipped. The live-job tests were replaced by one test that the three retired routes answer 404, with and without the live engine. |
| Live engine on msmarco1m (`--load ''`, port 18795) | `POST /api/load` 202 then loaded; `GET /api/query` 200; `GET /api/walk` 200 (`bb.walk/1`); `POST /api/search` 200 (typed text); `POST /api/loadtest/live` 404 |
| Production build and full Chrome suite (`PW_CHANNEL=chrome APP_PORT=18772`) | built; 46 passed, 0 failed, 0 skipped (2.8 min) |
| `ruff check --select F` on the changed Python | clean |

## B2 · Load Test page data, part 2: page-view fixes, two real runs, a small live run (November 21, 2026)

Backend only (`demo/loadview.py`, `demo/loadrule.py`, `demo/loadlive.py`, `demo/realload.py`, `app/server/engine.py`, `app/server/main.py`). Schema stays `bb.loadtest/1`: every B1 field, label and wording is unchanged; B2 only adds fields. Nothing here repeats or rewrites a run: stored runs are re-read from their `run.json`.

### B2.1 The two runs to show (quiet machine, this laptop)

| Experiment | Run (`GET /api/loadtest/runs/<exp>/<run_id>`) | Made at | Fixture |
| --- | --- | --- | --- |
| MS MARCO 1M · HNSW | `msmarco1m/20261121-104315` (180 runs, 5 methods) | `c220cf1`, clean tree, Apple M1 Pro, 7 workers, target 0.97 | `demo/fixtures/loadtest_run_msmarco1m.json` |
| GIST1M · HNSW | `gist1m/20261121-121844` (144 runs; one_shot_chosen skipped: "skipped: no one_shot knob reaches fixed ef's recall on the served requests") | same | `demo/fixtures/loadtest_run_gist1m.json` |

Both are `complete`, `quiet: true`, label "this laptop, real load; not a committed quiet-machine record". The fixtures are their page views exactly as the endpoint returns them (`fixture` names the source folder). Older runs were moved out of `$BUDGET_BEAM_DATA/app/loadtest/` and are not listed.

Real numbers (medians over 3 repeats):

| | MS MARCO 1M · HNSW | GIST1M · HNSW |
| --- | --- | --- |
| fixed ef capacity | 14,176 /s (L = 195) | 1,816 /s (L = 791) |
| Budget Beam capacity, over fixed ef | 22,510 /s, 1.588x | 2,100 /s, 1.156x |
| one-shot capacity, Budget Beam over it | 18,480 /s, 1.218x | 1,988 /s, 1.056x |
| one-shot at its chosen cap (tuned), Budget Beam over it | 20,672 /s, 1.089x | skipped |
| load control's capacity | 89,917 /s, `comparable: false` | 34,302 /s, `comparable: false` |
| open loop p99 at load 0.95: fixed / Budget Beam / one-shot / tuned one-shot | 4.18 / 1.23 / 2.56 / 0.90 ms | 23.0 / 10.3 / 13.9 / - ms |
| first overloaded load (every repeat): fixed / Budget Beam / one-shot / tuned one-shot | 1.2 / 1.8 / 1.5 / 1.5 | 1.2 / 1.2 / 1.2 / - |
| load control's recall gap at load 1.8 (gives up recall by design) | -0.0049 | -0.0189 |

Where Budget Beam is weaker in these runs: on MS MARCO the tuned one-shot (at its chosen cap) has a lower p99 than Budget Beam at loads 0.5 to 0.95 (0.71 against 1.05 ms at 0.5) and fixed ef has the lowest p99 at load 0.5 (0.69 ms); Budget Beam's capacity lead over the tuned one-shot is 1.09x. On GIST1M Budget Beam overloads at 1.2 like every other method without load control. Show these as they are.

### B2.2 New fields in a run view

| Field | Meaning |
| --- | --- |
| `overload_rule: {version: 2, rule, applied, stored_versions, changed_runs}` | The overloaded rule now: throughput below 0.98 of the offered rate, **or** the last third's mean queue wait above both 2x the first third's and the run's mean service time (a growth of a few microseconds can no longer trip it). Re-derived in the view for every open-loop run from its stored thirds and service mean; `stored_versions` [1] for the two B1 runs; `changed_runs` lists every run whose flag changed (`{n, method, load, repeat, as_stored, now}`). **For both real runs: none changed.** Replaces the rule text in B1.2. |
| `runs[i].overloaded_as_stored`, `overloaded_because_as_stored`, `overload_rule_as_stored` | The run's flag as `run.json` stored it (version 1 when absent). `runs[i].overloaded` and the points' `overloaded` are the re-derived ones. |
| `capacity[m].comparable`, `capacity[m].comparable_reason` | `false` only for `budget_beam+load_control`, reason **"load control shortens searches when the queue is long, so this is not its capacity at equal recall"**. The value stays; never rank it, ratio it or call it capacity. |
| `ratios: {note, capacity_vs_fixed: {m: ratio}, budget_beam_capacity_vs: {m: ratio}}` | The only ratios the page may show, from the capacity medians: `ratio = {value, reason, numerator: {method, field, value}, denominator: {method, field, value}}`, `field` like `capacity.budget_beam.median_per_s`. Any ratio with load control, a skipped method or a missing median has `value: null` and its `reason`; none is dropped. `note`: knobs matched on the open-loop requests; the capacity requests are a separate draw. |
| `closed_loop.note` | **"N users each waiting; do not compare these milliseconds with the timetable view"**: show it on every closed-loop block. |
| `closed_loop.reason` | live runs only: "not run: the live run is open loop only" (`clients: []`, every series `[]`). |
| `live` | live runs only (B2.3; removed in B3). |

`GET /api/loadtest/runs`: every row has `default` (bool). Per experiment, the latest complete run (by `started`) is `default: true`; a `running` or `incomplete` run is listed with its `status` and `status_reason` and is never default. Open the default run of the selected experiment; offer the others by `run_id`.

### B2.3 Small live run (only with the live engine; `capabilities.loadtest_live: true`)

**Removed in B3 (November 21): the routes, `demo/loadlive.py`, the busy guards and the fixture are gone. Kept as history.**

```
POST /api/loadtest/live {"experiment", "methods"?, "levels"?, "seconds"?}
  -> 202 {job, experiment, status: "queued"|"running", phase, progress, reason, request,
          label, created, started, finished, stop_requested, result: null}
GET  /api/loadtest/live/<job>        -> 200 the same object, updated
POST /api/loadtest/live/<job>/stop   -> 202 (stop at the next run boundary) | 200 if already over
```

- Defaults: methods `fixed`, `budget_beam`, `budget_beam+load_control`; levels 0.5, 0.95, 1.2; 3 s measured after 1 s warm-up; 1 repeat; the experiment's runner workers (7 on the four experiments) and target (0.97).
- Limits (422 `{error, limits}`, the error says which): at most 4 methods (must include `fixed`), 1 to 4 levels, each above 0 and at most 2, at most 5 s per run, about 60 s in total (estimate: 2 s capacity + every run's warm-up and window, lengthened by its drain above load 1). 400 for a malformed body or unknown experiment; 409 `{"error": "<exp> is not loaded", state}` (or "is loading") on any experiment but the loaded one, as `/api/query` answers; 409 `{"error": "busy: a live load run is in progress", job}` while a job runs; 503 with `--no-live`; 404 for an unknown or evicted job.
- Steps: quiet check (stored, never a refusal); one untimed pass of every method (live against replay); **fixed ef's capacity, all requests at once, about 2 s** (sized by a 512-request pilot, not counted); rates = level x that capacity; knobs matched on the counted requests by the runner's rule; open loop only, every level in increasing order, each run checked as the runner checks it. Only fixed ef's capacity is measured, so the other methods' capacity entries are null with "not run: the live run measures fixed ef's capacity only (it sets the rates)" and every ratio is null.
- States: `queued` (waiting for a query that is already searching) → `running` with `phase` ("quiet check", "warm-up", "capacity of fixed ef", "matching", "open loop <method> load <level>") and `progress` 0..1 → `complete` (`result` = the run view) | `stopped` (`reason` "stopped by request", `result` = the view of the runs done so far, `status: "stopped"`) | `failed` (`reason` names the failed check, e.g. "CheckFailed: live equals replay: ...", `result: null`: never numbers after a failed check).
- While a job runs (queued or running) `/api/query`, `/api/search`, `/api/walk` and `/api/load` answer **409 `{"error": "busy: a live load run is in progress"}`**; one job at a time. Results stay in memory for the last 5 jobs; nothing is written to disk (`result.live.written_to_disk: false`).
- `result` has the stored run view's shape (every key of B1.3 and B2.2) plus `live: {label, written_to_disk, quiet_check, machine_looked_busy, busy_because, quiet_note, capacity_seconds_target, capacity_pilot}`. `machine_looked_busy` is true when the start rule failed (battery, load average above 2) or a process used more than 10% CPU; `busy_because` lists why (e.g. "node at 54% CPU"). With the app and a browser open it will usually be true: show it.
- Label every live result **"live, this laptop, a few seconds, not a quiet machine"** (`result.label`, `labels.source` and `label` of the job), and say whether the machine looked busy.
- Fixture: `demo/fixtures/loadtest_live_job_synthetic.json` (a complete job on the tests' synthetic workspace, 0.3 s runs; shape only).

### B2.4 What the page must not do

- Show load control's capacity as a capacity, rank it, or put it in a ratio (`comparable: false`).
- Put closed-loop milliseconds beside open-loop (timetable) milliseconds, or compare them; keep `closed_loop.note` on every closed-loop block.
- Mix these real-load runs (or a live run) with the recorded quiet run 2 rows (`/api/loadtest/recorded`) as one result: different nights, settings and recall sources. Keep them as separate, separately labelled blocks.
- Show a live run's numbers as a quiet-machine result, beside the stored runs as if they were one, or compute a ratio or statistic in the browser (only `ratios` may be shown).

### B2.5 Checks

| Check | Outcome |
| --- | --- |
| Overloaded flag re-derived for the two real runs | none changed (`overload_rule.changed_runs` = [] on both) |
| `demo/tests/test_demo_realload.py` (B2 tests) | a last third of 4 µs over a first third of 1 µs (service 0.2 ms) is not overloaded; 5 ms over 0.1 ms is; stored version-1 flags re-derived with the stored flag kept; load control not comparable; ratios equal the medians' quotients with inputs named; default = latest complete per experiment |
| `app/tests/test_loadtest_server.py` (B2 tests) | live job end to end on the synthetic workspace: running then complete, the result's keys equal a stored run view's plus `live`, 9 checked runs; during the job `/api/query`, `/api/walk`, `/api/search`, `/api/load` and a second job answer 409; stop gives `stopped` with a partial view; an injected live-replay mismatch gives `failed` and no result; every limit answers 422; `--no-live` answers 503 |
| `make test`, `make test-app` | 535 passed, 1 skipped; 136 passed, 4 skipped (the groups-file checks, which need `BUDGET_BEAM_DATA`) |

## B1 · Load Test data: recorded load runs and real-load runs on this laptop (November 21, 2026)

Backend only; the Load Test page (`/load-test`) can be built from these three endpoints alone. All three are read-only, `Cache-Control: no-store`, work with `--no-live`, never load an experiment and never serve an npz file. Schema `bb.loadtest/1`, shared by recorded rows and real-load runs. Code: `demo/loadrec.py` (recorded), `demo/realload.py` + `loadplan.py` + `loadmeasure.py` (runner), `demo/loadview.py` (page view), `cpp/src/serve_closed.cpp` (closed loop). **No real-load run exists yet**: Sammarth runs it on a quiet machine (`demo/README.md`, "Real load"). Until then the page shows the recorded block and, for real load, "no run yet" from an empty `runs` list.

### B1.1 Endpoints

| Endpoint | Returns | Size |
| --- | --- | --- |
| `GET /api/loadtest/recorded` | `{schema, kind: "recorded", label, labels, how, units, experiments: [4 blocks]}` copied from `results/<exp>/loaded/*.json` | ~200 KB |
| `GET /api/loadtest/runs` | `{schema, root, runs: [{exp, graph, run_id, date, started, commit, dirty, status, status_reason, quiet, label, methods, methods_planned, levels, clients, n_runs}]}`, newest first | ~1 KB per run |
| `GET /api/loadtest/runs/<exp>/<run_id>` | one run's page view (below) | ~370 KB for a full plan (180 runs) |

`<exp>` must match `^[A-Za-z0-9_]+$` and `<run_id>` `^[A-Za-z0-9_-]{1,64}$`; anything else, or a folder without `run.json`, is 404 `{"error": "no such load-test run"}`. `status` is `running`, `complete` or `incomplete` (with `status_reason`; a `running` file whose process is gone is shown as `incomplete`, "interrupted: the runner stopped before the end"; a failed check names itself in `failed_check`).

### B1.2 Shared fields and units

A **point** (one method at one load level, or at one number of users) has every one of these keys; a null value always has its reason in `point.reasons[field]`:

| Field | Unit | Meaning |
| --- | --- | --- |
| `load` (open loop) / `clients` (closed loop) | fraction of fixed ef's capacity / users | the x axis |
| `rate_per_s` | requests per second | offered rate (open loop; null in closed loop: "not run: closed loop has no timetable ...") |
| `throughput_per_s` | requests per second | answers completed inside the measured window, per second |
| `latency_ms_mean`, `_p50`, `_p95`, `_p99`, `_p999`, `_max` | ms | finish - scheduled arrival (open) or finish - send (closed): queue wait counts |
| `service_ms_mean`, `service_ms_p99` | ms | finish - start of the search |
| `queue_wait_ms_mean`, `queue_wait_ms_p99` | ms | latency - service |
| `recall_mean` | fraction | tie-aware recall@10 from the returned answers (real load) / from the traces (recorded) |
| `recall_gap_vs_fixed` | fraction | recall_mean - fixed ef's on the same requests (>= 0 for every method without load control in the open loop) |
| `overloaded` | bool | any repeat overloaded (open loop); `overloaded_repeats` counts them |
| `repeats` | count | repeats the point's medians are over |
| `spread[field]` | as the field | [min, max] over the repeats (recorded: p99 only, from `p99_spread`) |

A point's value is the **median over its repeats**. A real-load run is overloaded when its throughput is below 0.98 of the offered rate or its mean queue wait in the last third of the window is more than twice the first third's (the queue keeps growing); its numbers are kept. A planned point that has not run yet has `repeats: 0` and every measure null with reason "not run".

### B1.3 Run view (`GET /api/loadtest/runs/<exp>/<run_id>`)

```
{schema, kind: "real_load", experiment, graph, run_id, status, status_reason, failed_check,
 date, started, finished, commit, dirty, chip, label, quiet,
 labels: {source, engine_only, engine_only_closed, queries, open_loop, closed_loop, target, workers},
 target, workers, k, n_test_queries, order_note, units, plan: {levels, clients, warmup, seconds,
 closed_seconds, repeats, idle},
 methods: [{id, label, tuned, status: "run"|"skipped", reason, knob, knob_calibration, knob_moved,
            knob_source, cap, load_gain}],                    # app order, every planned method
 capacity: {method: {median_per_s, min_per_s, max_per_s, per_repeat, reason}},
 fixed_capacity_per_s,
 open_loop:   {label, x: ["load", "rate_per_s"], levels, series: {method: [point by load]}},
 closed_loop: {label, x: ["clients"], clients, series: {method: [point by clients]}},
 latency_quantile_probabilities: "0 to 1 in 101 steps (0, 0.01, ..., 1)",
 runs: [{n, kind, method, load, clients, repeat, quiet_check, overloaded, overloaded_because,
         measures: {the point fields}, counts: {n_requests, n_counted, window_seconds},
         queue_wait_ms_thirds, reasons, checks, latency_quantiles_ms: [101 values]}],
 quiet_checks: [{when, time, power_source, on_battery, low_power_mode, thermal_warning,
                 load_average_1m, busy_processes, running, ok_to_start, not_ok_because}],
 warm_up}
```

Floats are rounded to 6 significant digits in the view (`run.json` keeps full precision); `latency_quantiles_ms` to 0.1 µs. Draw a run's latency distribution from its 101 quantiles (`runs[i].latency_quantiles_ms[j]` is the `j / 100` quantile of its counted requests).

Method ids and order: `budget_beam`, `budget_beam+load_control`, `one_shot_chosen` (`tuned: true`), `one_shot`, `fixed` (`demo/methods.py::LOADTEST_METHODS`, labels `demo/wording.py::LOADTEST_LABELS`). Skipped reasons the page may meet: "skipped: no cap chosen for this target on the calibration queries", "skipped: no tuned_caps record for this target (...)", "skipped: load control is off in this configuration (load_gain 0)", "skipped: no one_shot knob reaches fixed ef's recall on the served requests".

### B1.4 Recorded block (`GET /api/loadtest/recorded`)

Per experiment (msmarco1m, msmarco1m_nsg, msmarco1m_vamana, gist1m): `{experiment, graph, target, workers, seconds, fixed_capacity_per_s, methods, capacity, rows, open_loop: {label, x, levels, series, series_reasons}, closed_loop: null, closed_loop_reason: "not run: the recorded loaded runs were open loop only"}`. `rows` are the 18 record files, each field copied (`load, policy, target, workers, seconds, seeds, rate_per_s, fixed_capacity_per_s, load_gain, knob, knob_source, recall_mean, recall_gap_vs_fixed, service_ms_mean, latency_ms_mean, latency_ms_p50, latency_ms_p99, p99_spread`), `knob_source_plain` (the record's knob source in plain words), `source: {path, made_at, committed_in, date, chip, changed, dirty_when_made}`, and `latency_ms_p95, latency_ms_p999, latency_ms_max, service_ms_p99, queue_wait_ms_mean, queue_wait_ms_p99, throughput_per_s, overloaded, per_request` null with "not recorded". one_shot and one_shot_chosen are listed with status "not run" and the reason "not run: the recorded loaded runs had no one-shot row"; their series are `[]`. Capacity is recorded for fixed ef only. `how` says how the records were made (15 s runs, first 10% not counted, recall from the traces, median of 3 seeds).

Real example (MS MARCO HNSW, Budget Beam at load 1.2, `results/msmarco1m/loaded/1.2_budget_beam.json`, made at `cedd3e7`, committed in `047b8d3`):

```
{"load": 1.2, "policy": "budget_beam", "rate_per_s": 17019.84, "fixed_capacity_per_s": 14183.20,
 "knob_source": "half A, price lowered to match fixed ef's recall on the served requests",
 "recall_mean": 0.97378, "recall_gap_vs_fixed": 0.00013, "service_ms_mean": 0.2813,
 "latency_ms_mean": 0.3451, "latency_ms_p50": 0.2290, "latency_ms_p99": 1.4652, "p99_spread": "1.44-1.51",
 "latency_ms_p95": null, "reasons": {"latency_ms_p95": "not recorded", ...}}
```

Synthetic real-load point (fixture, Budget Beam at load 1.2; **shape only**, a 6,000-vector test graph): `{"load": 1.2, "rate_per_s": 117282, "repeats": 3, "throughput_per_s": 116563, "latency_ms_p99": 0.3719, "spread": {"latency_ms_p99": [0.3213, 16.89], ...}, "recall_gap_vs_fixed": 0.00174, "overloaded": true, "overloaded_repeats": 1}`.

### B1.5 Labels the page must show next to the numbers

- Recorded numbers: **"recorded, quiet machine (quiet run 2, Nov 15)"** (`label`).
- Real-load numbers: **"this laptop, real load; not a committed quiet-machine record"**, plus **"not a quiet machine"** when `quiet` is false (it is already in `label`).
- Always: `labels.engine_only` ("no web server; requests come from a timetable in the same program"; closed loop: `labels.engine_only_closed`), `labels.queries` (test queries), `labels.target`, `labels.workers`.
- Open loop: `open_loop.label`; closed loop: `closed_loop.label` ("N users each waiting for their answer (closed loop: the users slow down when the server does)").
- Tuned rows (`tuned: true`) kept apart from the default rules; load control labelled as giving up recall by design, with its `recall_gap_vs_fixed`.
- Overloaded points marked overloaded; skipped methods and null values shown with their reason.

### B1.6 What the page must not claim

- Not a web-server benchmark: no HTTP, no network, clients inside the same program, one laptop.
- Real-load runs are not committed records: never beside or in place of the recorded quiet-machine numbers as if they were one, never as a headline.
- Do not compare recorded and real-load milliseconds as a speedup (different nights, different settings: 15 s vs 30 s windows, recall from traces vs answers).
- The closed loop is not the main view (it hides queueing: the users slow down); no knob is matched there, so its recall gap is as measured.
- The synthetic fixtures are shape only.

### B1.7 Fixtures (`demo/fixtures/`, `PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --loadtest`)

- `loadtest_recorded.json`: the full recorded response (real records).
- `loadtest_run_synthetic.json`: a full run view (6 levels, 6 user counts, 5 methods, 3 repeats, 180 runs) on the tests' synthetic workspace, tiny loads, 2 workers, labelled not quiet; one_shot_chosen's cap 128 comes from a stand-in choice record. Shape only.
- `loadtest_runs_synthetic.json`: the list response with that run.

### B1.8 Checks

| Check | Outcome |
| --- | --- |
| `tests/test_serve_closed.py` | closed loop equals `_core.search` (ids, stops, final list, work, distances) for every policy kind on HNSW, NSG and Vamana, 1 and 3 users; in flight never above users; time limit; answer distances equal the search's |
| `demo/tests/test_demo_realload.py` | complete folder recomputes from its npz files (every measure and quantile); plan-only writes nothing; existing folder, busy machine, too many workers refused; injected live-replay mismatch stops the run, `incomplete`; matched knobs only add work on every spec and equal `loaded.matched_knob` for Budget Beam; overloaded flag at 2.5x capacity; skipped reasons |
| `demo/tests/test_demo_loadrec.py` | every recorded value equals its file (72 rows) |
| `app/tests/test_loadtest_server.py` | the three endpoints with and without live search, 404s, no experiment loaded |
| `make test` (core) | 535 passed, 1 skipped |
| `pytest demo/tests app/tests` | 119 passed, 4 skipped (the groups-file checks, which need `BUDGET_BEAM_DATA`) |
| `--plan-only`, msmarco1m and gist1m (read-only, nothing timed or written) | msmarco1m: 5 methods, about 91 min, 47.4M open-loop requests; Budget Beam's matched knob at the recorded capacity equals the recorded `loaded` knob (1.6753e-5). gist1m: about 78 min; one_shot_chosen (cap 768) is skipped there: "no one_shot knob reaches fixed ef's recall on the served requests" (fixed ef is at list size 791) |


## R2.4 · Every method kept, same-night tuned pairs, representatives inside their groups (November 21, 2026)

Made on the Mac with `.venv/bin/python`. Code in `6737596` (`demo/groups.py`, `demo/quiet_runs.py`, `demo/recorded.py`, tests). The four groups files and the four curated files were regenerated at `6737596` on a clean tree (`meta.git_dirty: false`), with the live re-check on (`checks: equal`) and the at_target check against the committed records (`equal`: 408 / 400 / 324 / 332 values). Only `$BUDGET_BEAM_DATA/demo/groups/` and `demo/curated/` were written. All changes are additive within `bb.groups/1`: compared with the previous files (made at `e8325a7`), **no existing number changed**. The differences are the new fields below, the reworded reason "not timed (T2b times 0.90 to 0.97 only)" → "not timed (the tuned rules were timed at 0.90 to 0.97 only)", one replaced representative (MS MARCO HNSW, Easy, 0.99: #3474 → #3853), and provenance. The curated lists are identical apart from `meta.generated`, `groups_generated` and `groups_sha256`.

### R2.4.1 `targets[t].methods` lists every method

`methods` is now always the full display order (`demo/methods.py::METHODS`): `fixed_matched, budget_beam, one_shot_best, one_shot_chosen, one_shot_cap256, one_shot, one_shot_staged, recall_target, patience, fixed, oracle`. Before, a method with no counted run was absent (e.g. `one_shot_best` at 0.97 on MS MARCO HNSW, the at32 rule). Each group's `at_target[method]` exists for every listed method. A method with no number has a `status` and a plain `reason`, and `record_status` keeps the record's own words:

| Status | Reason (screen text) | Where |
| --- | --- | --- |
| `not_timed` | not timed (rule on the at32 grid) | MS MARCO HNSW `one_shot_best` 0.97 |
| `not_timed` | not timed (rule on the at48 grid) | GIST1M `one_shot_best` 0.95, 0.97 |
| `not_timed` | not timed (the tuned rules were timed at 0.90 to 0.97 only) | `one_shot_best` at 0.98 and 0.99 (HNSW, Vamana), 0.98 (NSG, GIST1M) |
| `not_timed` | not timed (cap 512 / 384 / 768) | `one_shot_chosen` HNSW 0.98, NSG 0.97, NSG 0.98 |
| `unavailable` | no rule chosen at this target | `one_shot_best` NSG 0.99, Vamana 0.90, GIST1M 0.99 |
| `unavailable` | no cap chosen at this target (none reaches it on the calibration queries) | `one_shot_chosen` NSG 0.99, Vamana 0.90, GIST1M 0.99 |
| `unavailable` | the match's own reason (`targets[t].matched.reason`) | `fixed_matched` where there is no match: NSG 0.99, Vamana 0.90, GIST1M 0.98, 0.99 (before: absent) |

- `targets[t].not_run = {method: reason}`: methods with no counted replay at this target. They have **no** `means[method]` and no `vs_fixed_matched[method]` (those stay counted-only, never invented) and no `in_range[method]`.
- `fixed_matched` with a match is still `not_a_curve` (the replay reference), as before.

### R2.4.2 `at_target[method].pair_vs_budget_beam` (group `all` only; `one_shot_best`, `one_shot_chosen`)

Copied, never recomputed, from `results/<exp>/tuned/caps_timed/v1_vs_<method>_<t>_seconds.json` and `_ndist.json` (quiet run 7, Nov 18):

```
pair_vs_budget_beam = {
  direction: "ratio = the rival's cost / Budget Beam's, both from the same quiet-machine passes (...);
              above 1 = Budget Beam is cheaper (faster in time, fewer distances), below 1 = the rival
              is cheaper; the verdict is the record's, from Budget Beam's side (...)",
  rival_row,                         # the caps_timed row, equal to at_target[method].source.row (checked)
  n_queries, label: "quiet-machine record, same night",
  time: {ratio, low, high, verdict, record, made_at, committed_in, date, uncommitted},
  dist: {same fields, from the _ndist record},
  record, made_at, committed_in, date            # = time's
}
```

Where there is no pair: `pair_vs_budget_beam: null` and `pair_vs_budget_beam_reason`, e.g. "no same-night pair with Budget Beam at this target: not timed (rule on the at32 grid)" or "no same-night ratio at this target: the rival does not reach the target on the test queries (out of range)" (Vamana 0.92 `one_shot_chosen`, one-shot at cap 24). A pair with a point but no interval keeps `low`/`high` null and the record's verdict `unknown` (Vamana 0.92 `one_shot_best`, GIST1M 0.98 `one_shot_chosen`). Values (time ratio [interval] verdict; distance verdict):

| Graph | Target | one_shot_best | one_shot_chosen |
| --- | --- | --- | --- |
| MS MARCO HNSW | 0.90 | 0.980 [0.958, 0.992] loss; dist tie | 1.005 [0.984, 1.019] tie; dist win |
| | 0.92 | 0.974 [0.954, 0.995] loss; dist tie | 1.004 [0.977, 1.028] tie; dist win |
| | 0.95 | 1.000 [0.967, 1.031] tie; dist win | 1.009 [0.979, 1.051] tie; dist win |
| | 0.97 | null (at32 rule) | 1.030 [0.990, 1.113] tie; dist win |
| | 0.98 | null | null (cap 512) |
| | 0.99 | null | 0.925 [0.817, 1.107] tie; dist tie |
| NSG | 0.90 / 0.92 / 0.95 / 0.97 | 0.973 loss / 0.985 tie / 1.037 tie / 0.999 tie | 1.004 tie / 1.010 tie / 1.054 [1.014, 1.128] win / null (cap 384) |
| Vamana | 0.92 / 0.95 / 0.97 / 0.98 / 0.99 | 0.987 unknown / 0.983 tie / 1.013 tie / null / null | null (out of range) / 0.990 tie / 1.040 tie / 1.064 [1.014, 1.137] win / 0.964 tie |
| GIST1M | 0.90 / 0.92 / 0.95 / 0.97 / 0.98 | 0.990 tie / 0.992 tie / null (at48) / null / null | 1.022 win / 1.048 win / 1.045 win / 1.062 win / 0.983 unknown |

Test: `test_real_groups_keep_methods_pairs_and_representatives` compares every pair value, verdict, record path and `made_at` with the record files exactly, for the four generated files and the committed fixtures.

### R2.4.3 Representatives are members

`groups[g].representative` is always a member of `g`: the export's pick where it is one (`in_group: true`), otherwise the pick's own rule applied to the group's members (`picks.py`: Easy = smallest Budget Beam distances, ties by test index; Hard / later stop / loss = lower median of extra distances; Typical = lower median of the saving), with `applied_to: "members"`, `replaces: {test_index, why}` and the rule text ending "; applied to this group's members". Where there is none, `representative: null` and `representative_reason` (unavailable or empty group). Swept on every graph, target and group: the only replacement is **MS MARCO HNSW, Easy, 0.99: #3853** (was #3474, which is not in Easy). `in_group: false` no longer occurs; the build refuses to write a file with a representative outside its group (`check_representatives`). Group `all` still has no `representative` key (the UI uses the export's typical pick).

### R2.4.4 Checks

| Check | Outcome |
| --- | --- |
| `make test` (core) | 525 passed, 1 skipped |
| `pytest tests app/tests demo/tests` | 630 passed, 1 skipped (new: no method dropped, every representative a member, the members-only rule, plain reasons, pair values equal the records for 4 files + 5 fixtures) |
| groups ×4, live re-check, against the exports | `checks: equal` |
| at_target all against the committed records | `equal` ×4 |
| new files against the previous ones | no existing value changed (section intro) |

Regenerate: `PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp <exp>` (×4), then `-m demo.curated --exp msmarco1m msmarco1m_nsg msmarco1m_vamana gist1m`, then `-m demo.fixtures` and `-m demo.fixtures --curated msmarco1m 0.95`.

## R2.3 · Walk snapshots, curated Live Search lists, λ-chart states (November 20, 2026, 23:00–24:00)

Made on the Mac with `.venv/bin/python`. Code in `5fce237` (walk snapshots, `demo/curated.py`, `/data/curated/<exp>.json`, tests, regenerated walk fixture), on top of Codex's `45109be`. The curated files and their fixture were generated at `5fce237` on a clean tree. Data `~/bb-data`: only `demo/curated/` was written. All changes are additive. No existing field of the walk, `/api/query`, the groups files or the replays changed its value. The walk fixture's old fields are all byte-identical, including every coordinate. Only `projection.method`, `fields.shown` and `checks` (text) changed, and `fields.snapshots` was added.

### R2.3.1 Search walk: `methods[m].snapshots` (`GET/POST /api/walk`, `bb.walk/1`)

Each run method now has `snapshots`, ordered by step, one per stage it completed:

```
snapshots: [{
  stage,          # schedule index of the stage it closes; null for a one-shot finish
  phase,          # "stage" | "finish"
  list_size,      # that stage's list size (the finish: the method's final list size)
  after_step,     # the expansion step after which it holds = stages[stage].steps_end
                  #   (final snapshot: the method's last step = stop.exp = n_expanded)
  dist_so_far,    # distance computations at that point (= stages[stage].dist_end)
  hits,           # tie-aware hits in `ranked` (= stages[stage].hits_end)
  kind,           # "provisional" (the search went on) | "final" (the last one, at the stop)
  ranked: [{rank, id, distance, within_kth, in_exact_list}]   # as topk.list
}, ...]
```

- **Final.** The last snapshot is the only one with `kind: "final"`. It applies at the method's own stop. Its `ranked` equals `topk.list` exactly (ids, order, distances and marks), otherwise the request is **422** `walk refused: <m>: the final snapshot differs from the returned top-k`. A one-shot finish gives its final snapshot after the finish steps (`stage: null`, `phase: "finish"`). The stage it finished from still has its own provisional snapshot.
- **Single-stage methods.** Fixed ef, fixed ef (matched) and the oracle have exactly one snapshot, the final one. Budget Beam has one per checkpoint up to its stop: `stop_stage + 1` snapshots, the last one final.
- **Display rule (`fields.snapshots`).** A snapshot holds from its `after_step` until the next snapshot's `after_step`. Before a method's first snapshot there are no result markers, only visited nodes. A method with no intermediate snapshot (fixed ef, the oracle, or a Budget Beam that stops at its first checkpoint) shows nothing until its final snapshot. Two snapshots can share an `after_step` when a stage converges without expanding anything new; show the later one.
- **Where they come from.** The walk logs expansions, not lists. So each snapshot is the top-k of a fresh plain search (`_core.search`, one stage) at its list size. By the CLAUDE.md invariant, a resumed search equals a fresh search at the same list size (`tests/test_search.py`). Every snapshot is checked three ways: its distance and expansion counts equal the walk's at that stage end, its hits equal the step log's, and at grid sizes its ids and distances equal the query's cached (or live, for typed text) traces. Any mismatch is a 422. The C++ core was not changed.
- **Coordinates.** Every id in any snapshot is in `nodes`. The PCA is fitted on the union of expanded nodes, all snapshot ids and the exact top-k (`projection.method` says so). In practice this adds no nodes: when a stage converges, every node in its list has been expanded, so the union is unchanged. #2193's fixture still has 194 nodes and identical coordinates.
- **Absent method.** `{..., expansions: null, snapshots: null}`.

Sample (`demo/fixtures/walk_msmarco1m_0.95_2193.json`, #2193 "define seasickness", MS MARCO HNSW 0.95; `ranked` trimmed):

```json
"budget_beam": {"snapshots": [
  {"stage": 0, "phase": "stage", "list_size": 16, "after_step": 33, "dist_so_far": 796, "hits": 3,
   "kind": "provisional", "ranked": [{"rank": 1, "id": 480323, "distance": 0.622423529624939,
   "within_kth": true, "in_exact_list": true}, "... 9 more"]},
  "... stages 1-10 ...",
  {"stage": 11, "phase": "stage", "list_size": 192, "after_step": 194, "dist_so_far": 3517, "hits": 10,
   "kind": "final", "ranked": [{"rank": 1, "id": 480322, "distance": 0.48038527369499207,
   "within_kth": true, "in_exact_list": true}, "... 9 more"]}]},
"fixed_matched": {"snapshots": [
  {"stage": 0, "phase": "stage", "list_size": 100, "after_step": 107, "dist_so_far": 2183, "hits": 5,
   "kind": "final", "ranked": ["... 10 rows, equal to topk.list"]}]}
```

Budget Beam's hits at its 12 snapshots: 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 10 (list sizes 16 … 192, after steps 33, 35, 39, 42, 49, 57, 73, 89, 104, 132, 163, 194). The snapshots hold 22 distinct ids. Matched fixed ef has one final snapshot at step 107 with 5 hits.

**Legacy.** Walk responses or files made before `5fce237` have no `snapshots` key. Treat a missing key like a method with no intermediate snapshot: show visited nodes only, and the returned `topk.list` at the stop. Or keep today's "Checkpoint results unavailable" while searching. The served `/api/walk` always has the key once the server runs `5fce237` or later. **The app server running at the time (PID 81340, started 23:01) predates this commit and must be restarted** to serve `snapshots` and `/data/curated`.

### R2.3.2 Curated Live Search lists (`GET /data/curated/<exp>.json`, `bb.curated/1`)

- **Endpoint.** Read-only, `Cache-Control: no-store`, works with `--no-live`. A missing file is **404** `{"error": "no curated lists for this experiment", "generate": "PYTHONPATH=python ./.venv/bin/python -m demo.curated --exp <exp>"}`. `/data/index.json` adds `"curated": [<exp>...]`. Generated for all four graphs (`$BUDGET_BEAM_DATA/demo/curated/<exp>.json`, 77–123 KB, 0.5 s for all four). Nothing is searched or timed. The lists are a deterministic selection from the groups file, whose sha256 is recorded in `meta.source.groups_sha256`.
- **Shape.**

```
{schema: "bb.curated/1", experiment, version: "curated@1",
 meta: {generated: {date, git_sha, git_dirty, command}, source: {groups, groups_sha256, bundle,
        vectors, vectors_sha256}, groups_generated, n_test_queries, params, measures, all_order,
        fields, note},
 targets: {"<t>": {
   groups: {<g>: {group, label, group_version, version, status, reason, group_size, count,
                  ids, items: [{test_index, outcome, bin, text?}], pinned, bins, measure: {name, what},
                  criteria, seed, rejected: [{test_index, reason, near, cosine?}]}},
   all: {group: "all", label, version, status, count, ids, first_listed_in, order, dropped,
         group_size}}}}
```

- **Groups.** Every `bb.groups/1` group except `all`: `hard`, `later_stop`, `more_work_or_lower_recall`, `easy`, `typical_savings`, at all six targets. `status` is `available`, `empty` (eligible, no members) or `unavailable` (the group itself is unavailable at this target, `reason` copied from the groups file: NSG 0.99, Vamana 0.90 and GIST1M 0.98 / 0.99, where only Easy exists).
- **Selection (`criteria` holds it in plain words for each list).** Members at that graph and target are sorted by the group's own outcome measure, ties by test index:
  - `extra_dist` (Budget Beam's distances minus fixed ef (matched)'s) for hard, later_stop and more_work_or_lower_recall;
  - `saving` (its negative) for typical_savings;
  - `need_dist` (plain-search work to reach its own final recall) for easy.

  The sorted members are cut into min(25, group size) equal-count bins (`numpy.array_split`). Each round draws one query per bin, bins in order, each bin in a seeded random order (`numpy default_rng(seed)`, `seed = zlib.crc32("<exp>|<target>|<group>")`, stored per list). A query is skipped (listed in `rejected`) when its normalised text equals that of a query already chosen (NFKC, case-folded, non-alphanumerics collapsed to a space) or its unit-vector cosine to one is >= 0.92 (GIST1M: vector cosine, no text). #2193 is chosen first, and listed first, in Hard wherever it is a member (msmarco1m at every target; it is not in Hard on NSG, Vamana or GIST1M). Each list is ordered by its measure, ties by test index, with the pinned query first. `items[].outcome` is the measure's value copied from the groups file. `bin` is 0 for the lowest bin.
- **`all`.** The lists of a target in the order hard, later_stop, more_work_or_lower_recall, easy, typical_savings, each in its own order. A query already listed, or a near-duplicate of one listed (same rules), is kept only at its first place (`dropped` lists any). `first_listed_in` names its group. 115–124 ids where all five groups exist, 25 where only Easy does.
- **Sizes.** Every available list has exactly 25 ids (every group has at least 53 members). No query was rejected as a near-duplicate on any graph, so `rejected` and `dropped` are empty everywhere. On MS MARCO the closest pair inside any list has cosine 0.743 (median of the per-list maxima 0.594), and practically no pair of test queries reaches 0.92. On GIST1M, whose raw descriptors are all highly correlated, the closest pair in a list is 0.912 (median 0.886).
- **Sample** (`demo/fixtures/curated_msmarco1m_0.95.json`, MS MARCO HNSW 0.95; trimmed):

```json
"hard": {"group": "hard", "label": "Hard", "group_version": "hard@1", "version": "curated@1",
  "status": "available", "reason": null, "group_size": 101, "count": 25, "pinned": [2193], "bins": 25,
  "measure": {"name": "extra_dist", "what": "extra distances: Budget Beam's distances minus fixed ef (matched)'s (positive = Budget Beam did more work)"},
  "seed": 2879218563, "ids": [2193, 2683, 807, 546, "..."],
  "items": [{"test_index": 2193, "outcome": 1334, "bin": 12, "text": "define seasickness"},
            {"test_index": 2683, "outcome": 331, "bin": 0, "text": "what county is twin peaks california in"}, "..."],
  "rejected": []},
"all": {"group": "all", "status": "available", "count": 121, "group_size": 2500,
        "ids": [2193, 2683, 807, 546, "..."], "first_listed_in": {"2193": "hard", "2683": "hard"}, "dropped": []}
```

  Outcome ranges covered at 0.95: hard extra distances 331 to 3,072; later_stop 340 to 2,094; more_work_or_lower_recall −1,289 to 2,050 (negative = fewer distances but lower recall); easy need_dist 249 to 382; typical_savings 352 to 995 saved.
- **Legacy / missing file.** A 404 means no curated file. Every test query is still searchable. The picker can list the groups file's full `members` (with `query_text` on MS MARCO) and say "curated list unavailable" with the `generate` command. A curated file is a picker convenience, not a sample for any statistic (`meta.note`).
- **`GET /api/query` accepts any test query, curated or not. Test indices are not 0–2499.** The 2,500 test queries are the half-B rows of the bundle's 5,000 test vectors: indices between 1 and 4,998 (only 1,243 of them are below 2,500, and 0 is a calibration query). `/api/query` accepts exactly the 2,500 indices in `/api/experiments` `info.half_b_indices`, which equal the groups file's `test_index` and `targets[t].groups.all.members` (checked on all four graphs). Any other index, including a calibration query, is **400** "... is not one of the test queries". Random must therefore draw from `half_b_indices` or a group's `members`, never from `0..2499`. Today's UI already draws from `members` (`LiveSearch.tsx`, `MemberPicker.tsx`). Tested: the smallest and largest test index return 200, a calibration index 400 (`app/tests/test_server.py`).

### R2.3.3 λ chart (decision strip) states: `decisions[t]`

`decisions[t]` (export `queries[]`, replay files, `/api/query`, `/api/search`) is one character per checkpoint. Its length is the grid size (19 on every graph), aligned with `checkpoints.best[s]` (the bar) and `checkpoints.ratio[s]`, and with `price` (`/api/query`) or `targets[t].knobs.budget_beam` (export). It is made by `demo/export.py decisions()`, which thresholds the C++ scores of the **full-grid trace** at Budget Beam's price. That function asserts that the first `0` is exactly where the checked search stopped, else nothing is written. The default Budget Beam runs in step mode (`jump: false`): it is asked at every checkpoint in order until the first one below its price.

| Character, position | Meaning | Bar |
| --- | --- | --- |
| `1` before the stop | evaluated by the search: best score >= price, continue | keep |
| `0` at the stop (the first `0`) | evaluated by the search: best score < price, stop here | **keep, however short** (it is the stop's decision) |
| `0` or `1` after the stop | **not evaluated by the search.** The score comes from the full-grid trace (what the model would have scored had the plain search gone on), shown for display only | **safe to hide** |
| `-` (always the last position) | not evaluated: no stage follows the last checkpoint. `checkpoints.best[-1]` and `ratio[-1]` are `null` | no bar |

- **Stop index.** It is the position of the first `0`. If there is no `0`, it is the last position (`-`): the search ran to the last list size, and the stop needed no decision. It always equals the grid index of `rules[t].budget_beam.stop` (the stop list size), checked at generation. Using either needs no new rule in the browser.
- **Example**, #2193 at 0.95: `111111111110000000-`. Positions 0–10 were evaluated (continue), 11 was evaluated (stop, grid[11] = 192 = `rules["0.95"].budget_beam.stop`), 12–17 come after the stop (hide), 18 is `-` (no bar). At 0.90: `111110000000000000-`, stop at 5 (L 48). At 0.99: `111111111111111110-`, stop at 17 (L 768).
- **Unchanged and still not supplied:** which horizons were evaluated within a checkpoint. The search stops evaluating horizons at the first one worth its price, so a checkpoint makes 1 to 4 model calls (horizons of 1, 2, 4 and 8 stages). `stop.calls` gives only the total (15 for #2193 at 0.95, over 12 evaluated checkpoints). No data changed in this step.

### R2.3.4 Checks

| Check | Outcome |
| --- | --- |
| `demo/tests/test_demo_walk.py` (+2): for every policy at 0.95 and 0.99 on 3 test queries, the final snapshot equals the checked search's top-k (`/api/query` `results`) and its stop (list size, steps, distances, hits); snapshots in step order, one per stage (+1 for a finish), each equal to its stage end and to the step log at that step; single-stage methods have one; one-shot finishes and multi-snapshot walks both exercised; every snapshot id has coordinates; stage-end ids equal the cached traces; a search whose top-k comes back reordered is refused | pass |
| `demo/tests/test_demo_curated.py` (new, 6): membership respected, no duplicate ids, no pair at cosine >= 0.92 or equal normalised text in any list, #2193 pinned first in Hard (and first in `all`), its near-identical vector twin never kept and at most one of 30 queries with the same normalised text kept, sizes (25, all of a 7-member group, empty, unavailable with the reason), every bin drawn when nothing is rejected, deterministic output, seeds differ by list, `all` in its stated order, the synthetic experiment's real groups build, the msmarco1m 0.95 fixture | pass |
| `app/tests/test_server.py` (+1, 2 extended): `/data/curated` served with `--no-live`, 404 with the command, traversal refused, `/data/index.json` lists `curated`; walk over HTTP has snapshots whose final equals `topk.list` and whose ids are all in `nodes`; a reordered snapshot is 422; `/api/query` 200 for the smallest and largest test index, 400 for a calibration index | pass |
| `pytest demo/tests app/tests` | 89 passed (80 before) |
| `make test` (core) | 525 passed, 1 skipped (unchanged code) |
| real data: curated built twice for msmarco1m and gist1m | identical, and equal to the files on disk |
| real data: `info.half_b_indices` (`split_ab(5000)`) against each groups file's `test_index` | equal on all four graphs; every curated id is a test query |

### R2.3.5 Commands

```
BUDGET_BEAM_DATA=~/bb-data PYTHONPATH=python ./.venv/bin/python -m demo.curated --exp msmarco1m msmarco1m_nsg msmarco1m_vamana gist1m
BUDGET_BEAM_DATA=~/bb-data PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --curated msmarco1m 0.95
BUDGET_BEAM_DATA=~/bb-data PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --walk msmarco1m 0.95 2193
```
Rerun `demo.curated` whenever a groups file is regenerated. Its `meta.source.groups_sha256` names the groups file it was made from.

## R2.2 · Round 2, Step 2: search walk and wording (November 20, 2026, 14:00–15:00)

Made on the Mac with `.venv/bin/python`, wording commit `85f308f`, walk code in the commit after it, data `~/bb-data` (read only; nothing written there). Additive: no existing field of `/api/query`, `/api/search`, the groups files or the replays changed meaning.

### R2.2.1 Wording change

- The phrase is now **"test queries (not used to train the model or choose its settings)"** (was "test queries (never used to train or tune)"). Backend code changed: group rule `all` and `meta.note` (`demo/groups.py`), `recorded.note` (`demo/recorded.py`), Overview `note` (`app/server/overview.py`), fallback figure caption (`demo/fallback.py`). Both phrases live in `demo/wording.py`.
- Matched fixed ef now carries the note **"Fixed ef is matched to Budget Beam's recall on these same test queries."** wherever it is described: groups `targets[t].matched.note`, `meta.ratio.note`, appended to `meta.note`, and `meta.method_notes = {"fixed_matched": <note>}`; export `targets[t].fixed_matched.note` and `meta.method_notes`; replay index `method_notes`; `/api/query` and `/api/search` `methods.fixed_matched.note`; `/api/experiments` `info.targets[t].matched_note`; the walk's `methods.fixed_matched.note`; the at_target `fixed_matched` reason. Show the note next to any "fixed ef (matched)" label.
- Identifier values are unchanged (`half_b`, `population: "half_b"`, `queries_from: "half_b"`).
- **Files on disk were not regenerated** (exports, groups, replays, live fixtures): they still carry the old phrase and no `note` until regenerated (commands in R2.2.6). New responses from the running server (`/api/query`, `/api/search`, `/api/walk`, `/api/overview`) have the new wording at once.

**Strings the UI shows from `/data/<exp>.json` that carry old wording.** The UI reads these from the export and displays them; replace them in the UI, or regenerate the exports (re-measures their warm-cache probes):

| Field (where the UI shows it) | Value on disk (all four exports unless noted) | Problem |
| --- | --- | --- |
| `meta.random.rule` (Results, rule line under a random draw, `pages/Results.tsx`) | "uniform draws without replacement over all half-B queries (numpy default_rng(seed).choice), in draw order" | "half-B" |
| `targets[t].picks.typical.rule` (Results, example rule) | "median distance saving (matched fixed ef's distances minus Budget Beam's) over all half-B queries; lower median, ties by test index" | "half-B"; describes matched fixed ef without the note |
| `targets[t].picks.hard.rule` | "recall gained: of the queries where Budget Beam stops after matched fixed ef (a larger list size) and reaches higher recall, the median by extra distances (Budget Beam's minus matched fixed ef's); lower median, ties by test index; null if there is none" | no note |
| `targets[t].picks.hard_median.rule` | "median, by extra distances, of the queries where Budget Beam stops at a larger list size than matched fixed ef (whatever its recall); lower median, ties by test index; null if there is none" | no note |
| `targets[t].picks.loss.rule` | "median, by extra distances (Budget Beam's minus matched fixed ef's), of the queries where Budget Beam needs more distances than matched fixed ef or reaches lower recall; lower median, ties by test index; null if there is none" | no note |
| `targets[t].knobs.<m>.status` (shown as the "why" of a method that did not run, `lib/data.ts`) and `targets[t].recorded.rows[].status` (SpeedupChart) | e.g. "no cap reaches the target on half A", "no rule (rival_choice reached nothing on half A)" | "half A" (not forbidden by the wording rules; listed for completeness) |

Not shown by the UI today, but they carry old wording if a later step shows them: `meta.method_labels.fixed_matched` "fixed ef matched to Budget Beam's recall on all half-B queries", `targets[t].fixed_matched.label` "... by half B's recall)", `targets[t].recorded.note` "(half B: all 2,500 held-out queries; ...)". The UI's own hard-coded strings with "half A" / "half-B" / "held-out" (for example `features/Info.tsx`, `features/QueryGroups.tsx` " held-out queries", `pages/LiveSearch.tsx` "Enter a held-out query ID", `charts/SpeedupChart.tsx` "counted on held-out queries") are Codex's to change.

The groups files on disk (`/data/groups/<exp>.json`) are served as is: their `meta.groups.all.rule` and `meta.note` still say "(never used to train or tune)" and they have no `note` fields until regenerated with `demo.groups` (R2.2.6). The UI shows `meta.groups[g].rule` (`features/QueryGroups.tsx`).

### R2.2.2 Endpoint

| Request | Answer |
| --- | --- |
| `GET /api/walk?exp=<exp>&target=<t>&query=<test_index>[&methods=budget_beam,fixed_matched]` | the search walk of one test query, computed on demand (`demo/walk.py`) |
| `POST /api/walk {"experiment", "target", "text"[, "methods"]}` | the same for typed MS MARCO text (`methods` a list or a comma-separated string) |

- `methods` defaults to `budget_beam,fixed_matched`; any of the 11 method ids (`fixed_matched, budget_beam, one_shot_best, one_shot_chosen, one_shot_cap256, one_shot, one_shot_staged, recall_target, patience, fixed, oracle`); order kept, repeats dropped; an unknown id is **400**.
- Errors as `/api/query` and `/api/search`: **503** with `--no-live`; **409** `{error, state}` while the experiment is loading or not loaded; **400** for a missing or non-numeric query, an unknown experiment or target, or a test index that is not a test query; **501** for typed text where it cannot run (GIST1M, model or package missing); **422** `{"error": "walk refused: <method>: the walk's stop or top-k differs from the checked search"}` if any walk disagrees with the checked search.
- `/api/experiments` `info.capabilities.walk = true`.
- Nothing is timed, stored or precomputed: one request runs each method's checked search (`_core.search`, equal to the replay of the query's traces) and then `_core.walk`. Not timed per request here; the fixture run (experiment load plus one two-method walk) took 23 s on the M1 Pro. Requests are serialised with the live search (one at a time).

### R2.2.3 Response (`schema: "bb.walk/1"`)

```
{ schema, experiment, target, k,
  identity, query_text,                 # as /api/query (typed: as /api/search)
  graph: {kind, layer: "bottom"},
  methods_requested: [...],
  methods: {<m>: {
      method, label, status: "run" | <reason>, [note],          # note on fixed_matched
      rule: {curve, knob, schedule},
      start: {dist, hits, entry},        # before the first expansion: dist = HNSW descent + entry
      stop: {final_list, stop_stage, dist, exp, recall, calls, n_checks},
      stages: [{stage, list_size, steps_end, dist_end, hits_end}],   # stages 0..stop_stage
      finish: null | {list_size, from_step},                         # one-shot finish
      n_expanded, over_draw_limit,
      expansions: [{step, node, distance, dist_so_far, hits_so_far, stage, phase,
                    discovered_by}],
      topk: {k, returned, hits, recall, list: [{rank, id, distance, within_kth, in_exact_list}]}}},
      # a method not run: {method, label, status: <reason>, expansions: null[, note]}
  exact: {source, k, kth_distance, order, list: [{rank, id, distance}]},
  nodes: [{id, x, y, exact_rank}],       # every shown node, ascending id
  query: {x, y},
  edges: [[u, v], ...],                  # directed bottom-layer edges, both ends shown
  projection: {label: "a 2D projection, distances are not to scale", method, fitted_on,
               variance_share: [axis 1, axis 2]},
  draw_limit: {limit: 3000, over: [<m>...], note},
  fields: {steps, shown, edges}, ranking, checks }
```

- **Expansions.** `step` 1-based in expansion order; `node` the graph node (= base row); `distance` its squared L2 to the query (float32, as the core); `dist_so_far` / `hits_so_far` the distance count and top-k hits (tie-aware, `metrics.recall_limit`) right after this expansion; `stage` the grid index of the stage that expanded it (`null` in a one-shot finish, `phase: "finish"`); `discovered_by` the first earlier-expanded node whose bottom-layer neighbour list holds this node, i.e. the expansion that first scored it (`null` for step 1, the entry).
- **Stop.** The last expansion is the stop: `expansions[-1].dist_so_far == stop.dist`, `.hits_so_far == topk.hits`. `stages[s].steps_end` is the number of expansions done when stage `s` converged (Budget Beam's checkpoint `s`); a stage a policy skips still has its own end.
- **Shown nodes** = every node any requested method expanded, plus each method's top-k and the exact top-k. All methods share one set of coordinates: one PCA fitted on the shown nodes' vectors (float64 SVD, centred; each axis's sign makes its largest loading positive), the query projected with the same axes. `variance_share` says how much of the shown nodes' spread each axis holds (about 9% and 6% in the fixture): label it as a projection.
- **Limit.** A method that expands more than 3,000 nodes keeps every node; `over_draw_limit: true` and `draw_limit.over` name it (the UI must still handle it; nothing is dropped).
- **Default comparison.** Where `fixed_matched` has no match (for example Vamana 0.90) its entry has `status` "Budget Beam is out of range: nothing to match" and no expansions; ask for `methods=budget_beam,fixed` to show fixed ef at its calibrated setting, labelled.

### R2.2.4 Example (`demo/fixtures/walk_msmarco1m_0.95_2193.json`, 74 KB)

"define seasickness" (test query 2193), MS MARCO HNSW, target 0.95:

| Method | Stop L | Expanded | Distances | Hits | Stages |
| --- | --- | --- | --- | --- | --- |
| budget_beam | 192 (stage 11) | 194 | 3,517 | 10 of 10 | 12 (hits at stage ends 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 10) |
| fixed_matched (L = 100) | 100 | 107 | 2,183 | 5 of 10 | 1 |

194 shown nodes (fixed ef's 107 expansions are the first 107 of Budget Beam's: same entry 949608, same order), all 10 exact neighbours among them, 599 edges, `start.dist` 106. First expansions: step 1 node 949608 (distance 0.8841, 123 distances so far, discovered_by null), step 2 node 688241 (0.8004, 141, discovered_by 949608). These equal the Live Search fixture `live_msmarco1m_0.95_2193.json` (stop 192, 3,517 distances, recall 1.0; matched stop 100, recall 0.5).

### R2.2.5 Checks

| Check | Outcome |
| --- | --- |
| `tests/test_walk.py` (new, synthetic, HNSW / NSG / Vamana): `_core.walk` equals `_core.search` (final list, stop stage, work, top-k ids and distances) for every configured policy at 5 knobs each, plus a jumping Budget Beam (skips checkpoints) and a growing price, on 40 queries; one-shot finishes and multi-stage walks both exercised; a plain walk equals `expansion_order`; a full staged walk ends every stage at the cached trace's work and hits | pass |
| `demo/tests/test_demo_walk.py` (new): every method at 0.95 and 0.99 stops where `Live.query` does, same top-k; steps, stage ends, finish phase, `discovered_by` recomputed independently, edges and shown nodes; deterministic output; projection independent of row order; refusals; a tampered walk raises | pass |
| `app/tests/test_server.py` (+2): 503 / 400 / 409 / 501 / 422, capability flag, walk stops equal `/api/query`, nothing written | pass |
| `make test` (core) | 525 passed, 1 skipped (520 before) |
| `pytest demo/tests app/tests` | 80 passed (72 before) |

### R2.2.6 Regeneration commands (not run in this step)

The wording reaches the files on disk only when they are regenerated. The groups files (fast; `demo.groups` re-checks against the exports and records) and their fixture slices:
```
for e in msmarco1m msmarco1m_nsg msmarco1m_vamana gist1m; do
  BUDGET_BEAM_DATA=~/bb-data PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp $e; done
BUDGET_BEAM_DATA=~/bb-data PYTHONPATH=python ./.venv/bin/python -m demo.fixtures
```
The walk fixture: `BUDGET_BEAM_DATA=~/bb-data PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --walk msmarco1m 0.95 2193`.

## R2.1 · Round 2, Step 1: results data (November 20, 2026, afternoon)

Made on the Mac with `.venv/bin/python`, code at `045d085` (clean tree), data `~/bb-data`. Supersedes section 1's "Group timing: not supplied", section 2.6's "Time mode" and the `half_b` / held-out wording in user-visible strings. Everything is additive within `bb.groups/1`; no existing field changed its value (checked against the previous files: only the reworded rule strings differ).

### R2.1.1 New endpoints (read-only, `Cache-Control: no-store`, work with `--no-live`)

| Request | Answer |
| --- | --- |
| `GET /data/replays/<exp>/<test_index>.json` | one test query's saved replay: **exactly an export `queries[]` entry** (`test_index`, `path`, `checkpoints`, `rules[target][method]`, `decisions[target]`, `probe`) **plus `meta`** |
| `GET /data/replays/<exp>/index.json` | the store's index: `test_indices` (all 2,500), `probe_runs`, `label`, `date`, `git_sha`, `export_check`, `path_encoding`, `decision_codes`, `method_labels`, `grid`, `targets` |
| `GET /data/index.json` | adds `"replays": [<exp>...]` (experiments whose `index.json` exists) |

Errors: a non-numeric id (`abc`, `-1`, `12.5`) is **400** `{"error": "the test index must be a non-negative integer"}`; a numeric id with no file, or an experiment with no store, is **404** `{"error", "generate": "PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp <exp>"}`; leading zeros are read as the number (`0012` → `12.json`). Decode `path` with the export's `meta.path_encoding` (also in `index.json`).

`meta` of each replay file: `{schema: "bb.replay/1", experiment, test_index, probe_runs: 30, label: "warm cache, this laptop, not a recorded result", probe_note, date, git_sha, git_dirty, chip, counted_check: "equal to the export's stored entry" | "not stored in the export", shape}`. Show `label` next to any probe time; probe times are warm-cache single-query timings, never the quiet-machine records.

Generation: `PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp <exp>` (writes `$BUDGET_BEAM_DATA/demo/replays/<exp>/` only; `--estimate N` times N queries and writes nothing). Each file uses the export's own code (`export.query_entry`). **Check:** for every query the export stores, every counted field (`test_index`, `path`, `checkpoints`, `rules`, `decisions`, and the probe's visited checkpoints and list sizes) equals the export's entry exactly, else the run stops. Run count: 30 instrumented rounds per query (the export's own count); measured 0.35 s per query on msmarco1m (`--estimate 60`), actual runs on an M1 Pro: msmarco1m 867 s (14 min 28 s wall), msmarco1m_nsg 1,227 s, msmarco1m_vamana 950 s; about 59 MB per experiment. **GIST1M has no store yet**: its run was stopped after 125 of 2,500 queries in 2.5 h because the machine was swapping (9.2 GB swap in use with other apps open; ~70 s per query instead of about 1 s), and the partial files were deleted (no index; their probe times were made under swapping). Run it with memory free: `PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp gist1m`. Until then `/data/replays/gist1m/<id>.json` is 404 with that command and `/data/index.json` lists `"replays": ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana"]`. msmarco1m's store was made on a clean tree (`git_dirty: false`); NSG's and Vamana's say `git_dirty: true` because this section and the fixtures were uncommitted while they ran (code unchanged at `045d085`).

### R2.1.2 `targets[t].groups[g].at_target` (group comparison at exactly the target)

Per method of `targets[t].methods`, for every group with `status: "available"` (`null` for unavailable or empty groups):

```
at_target[method] = {
  status: "available" | "out_of_range" | "not_timed" | "not_a_curve" | "no_record" | "unavailable",
  reason,                                  # when not available
  n,                                       # group size
  source: {step: "pareto" | "tuned" | "tuned_caps_timed", record, curve_record, row, timings,
           timings_id, made_at, date, chip, n_queries, n_passes, tuned, bracket_ok,
           bracket_knob_limit, label: "quiet-machine record"},
  denominator: {method: "fixed", row: "fixed", record, what},
  time: {status, mean, denominator_mean, ratio, low, high, verdict, recall_mean,
         denominator_recall_mean, points: {ladder_index: [a, b], weight}, denominator_points,
         unit: "ms per query (each query's fastest of the record's passes)", [interval_note]},
  dist: { same fields, unit: "distance computations per query" },
  recall: {time_point, dist_point, note},
  [reference: "the denominator itself: ratio 1 by definition"]   # fixed only
}
```

- **What it is.** Each method is placed at the operating point its committed record uses for exactly the target mean recall over **all** test queries (pareto's estimator: the ladder's frontier, log cost interpolated between the two ladder points around the target). That point (the same two ladder points and weight, in `points`) is kept for every group; the group's mean time and distances are read there. `ratio = denominator_mean / mean` (above 1 = the method costs less than fixed ef on these queries). The denominator is the record's own fixed ef, timed in the same passes.
- **Recall differs inside a group.** At an operating point placed on all queries, a group's mean recall is not the target: `recall_mean` (method) and `denominator_recall_mean` (fixed ef) are both given and must be shown beside the ratio. Example: Hard at 0.95 on MS MARCO HNSW, Budget Beam 0.785 vs fixed ef 0.626.
- **Sources.** The record the export's published row copies (`recorded.py`): pareto for the default rules, fixed ef and the oracle; `tuned/caps_timed` (else `tuned/pareto`) for one_shot_cap256; the caps_timed row the pair records name for one_shot_chosen and one_shot_best. **Ratios are within one source (one timed night): never put milliseconds of two sources side by side** (`source.step` differs: e.g. one_shot_best's fixed ef is caps_timed's, Budget Beam's is pareto's).
- **Intervals.** The record's own draws (1,000, seed 0, passes drawn too), restricted to the group: in each draw the operating point is placed on all queries as the record does, and the group's mean is over the drawn copies of its members; 95 % percentile, unknown draws kept (`evaluate.interval`). Groups below 20 queries: `low`/`high` null and `interval_note`.
- **Statuses.** `out_of_range` = the record does not reach the target on all test queries (no numbers); `not_timed` = a tuned rule the quiet runs did not time (`reason` from the record, e.g. "not timed (cap 512)", "not timed (grid at32)"); `not_a_curve` = `fixed_matched` (use `vs_fixed_matched` for it; at the target its place is fixed ef on its ladder); oracle `time.status = "unavailable"` (a bound, never timed), `dist` available. A method with no timed rule is never absent from `methods` because of this (only `methods` itself decides the rows).
- **Group time status.** `groups[g].time = {status: "available", field: "at_target", what}` when any method has time, else the old `{status: "unavailable", reason}` (unavailable / empty group, or no records). `meta.time` describes both; `meta.at_target` has the definition text.
- **HARD CHECK (done on all four files).** For group `all`, every estimate and interval (time and distance: mean at the target, ratio, low, high) equals the committed record to 1e-9 relative, else no file is written: msmarco1m 408 values / 53 records, msmarco1m_nsg 400 / 53, msmarco1m_vamana 324 / 43, gist1m 332 / 43, all `equal` (`meta.checks.at_target`). The timings files are paired with their records by `timings_id` and commit, and every curve's points equal its record's.
- **Membership unchanged.** Groups still come from the counted replays at half-A knobs; Hard, later stop, more work or lower recall and Typical savings are selected by outcomes, so `at_target` ratios inside them describe those queries, not a query type.

Real values (`demo/fixtures/groups_at_target_msmarco1m_0.95.json`; time ratio [interval], distance ratio):

| Graph, target | Group (n) | Budget Beam | one_shot_best | one_shot |
| --- | --- | --- | --- | --- |
| MS MARCO HNSW 0.95 | All (2,500) | 1.331 [1.255, 1.397], 1.389 | 1.333 [1.264, 1.386], 1.329 | 1.103 [1.023, 1.185], 1.114 |
| | Hard (101) | 0.565 [0.529, 0.605], 0.610 (recall 0.785 vs 0.626) | 0.705 [0.667, 0.739], 0.711 | 0.309 [0.276, 0.345], 0.323 |
| | Easy (625) | 2.355 [2.106, 2.584], 2.365 | 1.990 [1.862, 2.103], 1.969 | 3.005 [2.662, 3.351], 2.874 |
| | Typical savings (1,250) | 1.670 [1.536, 1.802], 1.708 | 1.568 [1.473, 1.645], 1.552 | 1.827 [1.642, 2.021], 1.793 |
| | More work or lower recall (440) | 0.788 [0.748, 0.822], 0.845 | 0.920 [0.878, 0.955], 0.924 | 0.507 [0.467, 0.552], 0.526 |
| MS MARCO NSG 0.95 / 0.97 | All | 1.414 [1.356, 1.500] / 1.572 [1.405, 1.722] | 1.363 / 1.580 | 1.153 / 1.357 |
| MS MARCO Vamana 0.95 / 0.97 | All | 1.181 [1.135, 1.240] / 1.485 [1.397, 1.578] | 1.209 / 1.467 | 1.141 / 1.363 |
| GIST1M HNSW 0.95 / 0.97 | All | 1.121 [1.096, 1.152] / 1.165 [1.131, 1.207] | not run (at48 rule) | 1.048 / 1.100 |

"All" equals the published numbers (e.g. 1.33× [1.25, 1.40] at 0.95 on MS MARCO HNSW). At 0.97 on MS MARCO HNSW one_shot_best is the at32 rule (not in `methods`); one_shot_chosen there is the caps_timed one_shot_cap256 row. Examples of other statuses: MS MARCO HNSW 0.98 `one_shot_cap256` `out_of_range`, `one_shot_chosen` `not_timed` ("not timed (cap 512)").

### R2.1.3 `query_text` and wording

- `query_text: {"<test_index>": text}` for all 2,500 test queries on msmarco1m, msmarco1m_nsg and msmarco1m_vamana, from the verified `~/bb-data/demo/text/msmarco1m.sqlite` (`demo/text.py`); `meta.query_text = {status: "available", field, namespace, keys: "test_index (as a string)", file, query_rows_digest, sample_cosine_min, sample_sizes, threshold}`. E.g. `"2193": "define seasickness"`. GIST1M: no `query_text` key; `meta.query_text = {status: "unavailable", reason: "this corpus has no source text (GIST1M vectors are image descriptors)"}`.
- User-visible strings written by the backend now say "test queries (never used to train or tune)" instead of half-B / held-out: group rules and note, the matched fixed ef label and rule, pick rules, the recorded note, the Overview note, Live Search notes and errors (`"... is not one of the test queries (half B)"`), the fallback figure. Identifier values are unchanged (`meta.queries_from: "half_b"`, `identity.population: "half_b"`), so existing UI gates keep working. **The demo exports on disk (`/data/<exp>.json`) were not regenerated** and still carry the old wording in `method_labels`, pick rules and `recorded.note`; regenerate them with `demo.export` if the UI shows those strings (the regeneration re-measures their warm-cache probes).
- `meta.replay_store = {endpoint, index, what, generate}` names the replay store.

### R2.1.4 Fixtures (`demo/fixtures/`)

New: `groups_at_target_msmarco1m_0.95.json` (every group's `id, label, status, count, time, at_target` at 0.95 plus `meta.time`, `meta.at_target`, `checks`), `replay_msmarco1m_2193.json` (a Hard query's full replay file). Regenerated: `groups_*.json` slices (now with `at_target`, `query_text` and the new wording), `groups_edge_cases.json`, `groups_legacy_cases.json`. The live fixtures are unchanged (not re-run).

### R2.1.5 Checks

| Check | Outcome |
| --- | --- |
| `make test` (core) | 520 passed, 1 skipped (before and after) |
| `pytest demo/tests app/tests` | 72 passed (57 before; 15 new: `test_demo_at_target.py` 9, `test_demo_replays.py` 4, groups 1, server 1) |
| groups ×4, live re-check on, against the exports | `checks: equal` |
| at_target "all" against the committed records | `equal` ×4 (1,464 values, 192 records) |
| new groups files against the previous ones | every existing data field equal; only reworded rule strings differ |
| replay store, counted fields against the export's stored queries | equal: msmarco1m 39 / 39, msmarco1m_nsg 37 / 37, msmarco1m_vamana 34 / 34 (2,500 files each); GIST1M not generated (see R2.1.1) |
| replay fixture #2193 at 0.95 | Budget Beam stop 192, 3,517 distances, recall 1.0; matched fixed ef stop 100, recall 0.5 (as the Live Search fixture) |

## 0. How this session ran, and what that means for the evidence

- The session ran in the cloud with read/write access to `~/Code/budget-beam` and `~/bb-data` through a Linux VM on the Mac. It **could not run the project's `.venv/bin/python`** (a macOS interpreter) or the macOS `_core` build, and could not reach `~/.cache/huggingface` (access was declined).
- To still produce real numbers, I built the same C++ core for Linux in a scratch copy (`$HOME/bbwork`, Python 3.12 via uv, nothing in the repo or `.venv` touched). On Linux the **live search does not reproduce the Mac traces bit for bit** (one_shot and Budget Beam stops/work differ on a few queries, caught by `rules.run_rule`). So:
  - The three MS MARCO groups files were made with `--replay-only`: the Mac-made cached traces replayed by the C++ policies, without the live re-check. **Every shared number then equalled the Mac-made exports** (counts, list sizes and replay rows exactly; means within 1e-6 relative) (`meta.checks.status = "equal"`, 616 / 551 / 518 values per file: all aggregates, matched list sizes, pick pools, loss counts and every stored replay row). Each file says so in `meta.generated.mode` and `platform: "Linux aarch64"`.
  - No real Live Search response could be made here. The code path is tested on the synthetic space.
- **Authoritative run = section 4 on the Mac** with `.venv/bin/python`. It regenerates all four groups files with the live re-check (mode "every stop ... checked against the untimed live search"), builds the text file, writes real Live Search fixtures and runs the tests.

## 1. Status

| Feature | Status | Where |
| --- | --- | --- |
| Results group contract, all four graphs | **Ready**, generated on the Mac with the live re-check, `checks: equal` (616 / 551 / 518 / 436 values) | `~/bb-data/demo/groups/{msmarco1m,msmarco1m_nsg,msmarco1m_vamana,gist1m}.json`, served at `/data/groups/<exp>.json` |
| Easy / Typical semantics | **Decided** (Easy revised, Typical approved), section 2.3 | `demo/groups.py` `GROUPS` |
| Legacy null contract | **Decided**, section 2.5 | `demo/groups.py::legacy_group_count`, `demo/fixtures/groups_legacy_cases.json` |
| Live Search: ranked top-k per method, exact reference, identity, capabilities | **Ready**, real held-out responses `matches_export: true` | `demo/live.py`, `demo/hits.py`, `/api/query` additive fields, `demo/fixtures/live_msmarco1m_0.95_{2193,1624}.json` |
| MS MARCO text (query + passage) | **Ready**: built offline from the HF cache, sample re-embedding min cosine 0.99999997 (256 queries, 256 passages), digest checked | `~/bb-data/demo/text/msmarco1m.sqlite` (384 MB) |
| Typed (custom) MS MARCO text | **Ready** | `POST /api/search`, `demo/fixtures/live_msmarco1m_0.95_custom.json` |
| Missing matched baseline in Live Search | **Real fixture** (Vamana 0.90) | `demo/fixtures/live_msmarco1m_vamana_0.9_2193.json` |
| Group timing, group path curves | Timing **Ready (R2.1)**: `at_target` from the quiet-run records; path curves: not supplied (the replay store, R2.1.1, has every query's path) | `groups[g].at_target`, `/data/replays/<exp>/<test_index>.json` |

### Files touched

New: `demo/groups.py`, `demo/hits.py`, `demo/text.py`, `demo/fixtures.py`, `demo/tests/test_demo_groups.py`, `demo/fixtures/*.json` (6 files), `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md`.
Changed (additive, on top of the existing uncommitted edits): `demo/rules.py` (`run_rule` also returns the live search's `ids`/`dists`; optional `queries`/`kth` for typed text), `demo/live.py` (ranked results, exact list, text, identity, capabilities, `custom`), `app/server/main.py` (`/data/groups/<exp>.json`, `groups` in `/data/index.json`, `POST /api/search`), `app/server/engine.py` (`custom`), `demo/tests/test_demo_live.py` (+2 tests), `app/tests/test_server.py` (index assertion now includes `"groups": []`, +2 tests), `docs/CLAUDE_UI_DATA_REQUESTS.md` (status section).
Data: `~/bb-data/demo/groups/` (new folder, three files). No export, record, cache or anything under `results/` was written. Stray: my first VM import left three `python/budget_beam/__pycache__/*.cpython-310.pyc` files (ignored by git; harmless; delete if you like).
Not touched: anything under `app/web/`, `docs/UI_*.md`, `results/`, `python/`, `cpp/`.

## 2. Results contract (`bb.groups/1`)

**Endpoint** `GET /data/groups/<exp>.json` (read-only, `Cache-Control: no-store`). Missing file → `404 {"error": "no groups file for this experiment", "generate": "PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp <exp>"}`. `GET /data/index.json` now also returns `"groups": [<exp>...]` (additive). The demo export `/data/<exp>.json` is unchanged; Results keeps working with live search off.

**Generation** `PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp <exp>` (about 25 s each for MS MARCO on the Linux harness; GIST1M ~1–2 min and ~5 GB on the Mac). Writes `$BUDGET_BEAM_DATA/demo/groups/<exp>.json` only. Refuses to write if any shared number differs from `$BUDGET_BEAM_DATA/demo/<exp>.json`.

### 2.1 Shape

```
{ "schema": "bb.groups/1",
  "meta": { experiment, dataset, graph, n (2500), k (10), grid, targets, method_labels,
            git_sha, git_dirty, config_digest, half_sizes, split_check,
            generated: {date, git_sha, git_dirty, command, platform, mode},
            groups: {<id>: {version, label, needs_match, rule}},     # definitions shown in the UI
            ratio: {estimator, direction, reference, unit, interval}, time, signs, in_range,
            note, units, checks: {status: "equal", values_checked, export: {path, git_sha, date, config_digest}} },
  "test_index": [2500 ints, ascending],          # row order for every per-query array
  "need_list": [...], "need_dist": [...],        # method-neutral difficulty (Easy)
  "replay":    [2500 bools],                     # a saved replay exists in the demo export
  "targets": { "0.95": {
      "matched": {status, reason, list_size, budget_beam_in_range, rule},
      "methods": [ordered method ids present],   # METHODS order; fixed_matched first when matched
      "in_range": {method: bool},                # label out-of-range methods, never drop them
      "rows": {bb_stop, bb_dist, bb_recall, [fm_stop, fm_dist, fm_recall, extra_dist,
               recall_change, more_work, lower_recall]},   # fm_* only when matched available
      "flag_counts": {more_work, lower_recall, both, either},   # when matched
      "overlap": {hard_and_more_work_or_lower_recall, hard_and_later_stop},
      "groups": { all | hard | later_stop | more_work_or_lower_recall | easy | typical_savings: {
          id, label, version, rule, needs_match, eligible,
          status: "available" | "empty" | "unavailable", reason,
          count, members: [test_index...] (sorted), replay_members: [...],
          means: {method: {n, recall_mean, dist_mean, exp_mean, calls_mean}},
          vs_fixed_matched: {method: {status, n, estimate, low, high, reference_dist_mean,
                             method_dist_mean, reference_recall_mean, method_recall_mean, [bound]}}
                            | {status: "unavailable", reason},
          time: {status: "unavailable", reason},
          representative: {pick, test_index, rule, in_group} | null } } } } }
```

Status values, which the UI must keep apart:

| Case | `status` | `count` | `members` |
| --- | --- | --- | --- |
| Group computed, has queries | `available` | > 0 | full sorted list |
| Group computed, nobody qualifies | `empty` | 0 | `[]` |
| Group needs the match and there is none | `unavailable` (+ `reason`) | `null` | `null` |
| No groups file (old data, GIST1M today) | HTTP 404 | — | fall back to section 2.5 |

`matched.status` is `available`, `budget_beam_out_of_range` or `no_matched_list_size`. A numeric `list_size` can survive an out-of-range Budget Beam (NSG 0.99 has `list_size: 1012`); eligibility is `status == "available"` only.

### 2.2 Rules and sign conventions

- `extra_dist` = Budget Beam's distances − matched fixed ef's (positive = Budget Beam did more work). `recall_change` = Budget Beam's tie-aware recall@10 − matched fixed ef's (positive = more true neighbours). `more_work` / `lower_recall` are the two separate loss flags.
- Matched fixed ef is the export's (`matched.py`): matched once on all 2,500 half-B queries, **never re-matched per group**. So mean recall can differ by method inside a group; every comparison carries both sides' achieved recall.
- **Right chart ratio**: `estimate = mean(matched fixed ef distances over the group) / mean(method distances over the same queries)`. Above 1 = the method computes fewer distances (same direction as the published chart). Interval: `budget_beam.evaluate.paired_ratio_ci`, 2,000 paired resamples of whole queries, seed 0, 95 % percentile; **only for groups of ≥ 20 queries** (`low`/`high` null and `interval_note` below that). `fixed_matched` is `status: "reference"`, estimate 1. `oracle` carries `bound: true` (it sees true recall). Every method run at the target is present on identical IDs, so coverage is always the full group; out-of-range methods are marked in `in_range`.
- These ratios are **counted distances at half-A knobs on half B, descriptive per group**. They are not the published equal-recall speedups (e.g. MS MARCO HNSW 0.95 All: 1.487× here vs the published 1.39× distances / 1.33× time at exactly 0.95). Hard, later stop, more work or lower recall and Typical savings are selected by the outcomes they compare, so their ratios describe those queries, not a query type. Show `meta.note` (or a short version) next to the right chart.

### 2.3 Group definitions (decided)

| id | version | Rule | Needs match |
| --- | --- | --- | --- |
| `all` | all@1 | every half-B query | no |
| `hard` | hard@1 | Budget Beam stops at a larger list size **and** reaches higher recall than matched fixed ef (= export `picks.hard.pool`) | yes |
| `later_stop` | later_stop@1 | larger list size, any recall (= `picks.hard_median.pool`) | yes |
| `more_work_or_lower_recall` | …@1 | more distances **or** lower recall, union counted once (= `picks.loss.pool` = `fixed_matched.losses`) | yes |
| `easy` | easy@1 | **Revised.** The `floor(n/4)` queries a *plain search* finishes with the least work: sort by (`need_dist`, test index), ranks [0, q). `need_list` = smallest list size whose recall equals the best recall at any size k…1024 (cached list curves); `need_dist` = its distances | no |
| `typical_savings` | …@1 | **Approved as proposed.** Sort by (saving = matched fixed ef − Budget Beam distances, test index), ranks [q, n − q), q = floor(n/4) | yes |

Why Easy changed: the UI proposal ranked by Budget Beam's own distances, which selects queries where Budget Beam stopped early and then compares Budget Beam inside that selection. The revised rule depends on neither compared method's stop, so the Easy comparison is fair (MS MARCO HNSW 0.95: Budget Beam 558 vs matched fixed ef 1,469 distances, recall 0.9997 both). The saved Easy/Typical picks stay as representatives (`representative.in_group` says whether the old pick is in the new group; at MS MARCO HNSW 0.95 #1101 and #711 are).

### 2.4 Real payload (MS MARCO HNSW, 0.95; trimmed; full file in `demo/fixtures/groups_msmarco1m_0.95.json`)

```
matched: {status: available, list_size: 100, budget_beam_in_range: true}
flag_counts: {more_work: 264, lower_recall: 176, both: 0, either: 440}
overlap: {hard_and_more_work_or_lower_recall: 101, hard_and_later_stop: 101}
rows (first 3): test_index [1,2,4]  bb_stop [192,16,16]  bb_dist [2736,486,505]  bb_recall [1.0,1.0,1.0]
                fm_stop [100,100,100] fm_dist [1736,1477,2139] fm_recall [0.9,1.0,1.0]
                extra_dist [1000,-991,-1634] recall_change [0.1,0,0] more_work [T,F,F] lower_recall [F,F,F]
all:  count 2500, replay_members [80,204,387,571,711,...] (39)
      means  fixed_matched recall 0.95576 dist 1743.4884 | budget_beam 0.95532 / 1172.8608 | one_shot_best 0.95528 / 1264.6096
      vs_fixed_matched budget_beam 1.48653 [1.45249, 1.52132] | one_shot_best 1.37868 [1.35438, 1.40241]
hard: count 101, members [1,233,245,278,305,...], replay_members [1624,2193,2439,3934,4100]
      means  fixed_matched 0.64257 / 2140.60 | budget_beam 0.83861 / 3394.15 | one_shot_best 0.76337 / 2938.90
      vs_fixed_matched budget_beam 0.63067 [0.61355, 0.64736] (more work, recall +0.196)
      representative {pick: hard, test_index: 2193, in_group: true}
counts at 0.95: all 2500, hard 101, later_stop 264, more_work_or_lower_recall 440, easy 625, typical_savings 1250
```

Unavailable case (MS MARCO NSG, 0.99; `demo/fixtures/groups_msmarco1m_nsg_0.99.json`): `matched {status: budget_beam_out_of_range, list_size: 1012, budget_beam_in_range: false}`; `hard {status: unavailable, count: null, members: null, vs_fixed_matched: null}`; `easy.count 625`; `all.vs_fixed_matched {status: unavailable, reason: ...}`. Same at Vamana 0.90 (`list_size: 16`).

Counts per cell (preview files):

| | 0.90 | 0.92 | 0.95 | 0.97 | 0.98 | 0.99 |
| --- | --- | --- | --- | --- | --- | --- |
| HNSW L / hard / union | 36 / 135 / 710 | 51 / 112 / 524 | 100 / 101 / 440 | 168 / 89 / 555 | 275 / 86 / 464 | 516 / 61 / 492 |
| NSG | 42 / 89 / 628 | 55 / 101 / 457 | 105 / 95 / 402 | 221 / 77 / 419 | 354 / 83 / 623 | out of range |
| Vamana | out of range | 23 / 72 / 535 | 37 / 87 / 579 | 74 / 82 / 486 | 109 / 67 / 350 | 222 / 53 / 339 |

No real cell has an eligible empty group or a query with both loss flags (`both` = 0 in all 16 eligible cells: on one search path more work means a longer list, which cannot lower recall). Those two cases are in `demo/fixtures/groups_edge_cases.json` (toy arrays run through the same `target_block`, labelled synthetic).

### 2.5 Legacy exports and the null question (answer to the open request)

For exports without a groups file, `demo/groups.py::legacy_group_count` is the reference; `demo/fixtures/groups_legacy_cases.json` lists six cases with expected outputs.

- **Yes, for D3+ exports an eligible null is a certified zero.** Since `236b2ef` (`demo/picks.py` is byte-identical since then), `export.py` puts `fixed_matched` into the runs exactly when the match exists and Budget Beam is in range, and `pick()` then writes null only for an empty pool. Identify those exports by **`meta.picks` being present** (added in D3). So: `meta.picks` present + `budget_beam_in_range` + non-null `list_size` + `picks.hard === null` → count 0.
- **Pre-D3 exports (no `meta.picks`)**: their `picks.hard` / `picks.loss` compare with *half-A* fixed ef, not matched fixed ef (D2 `pick()`), so they are not Hard / Loss groups at all. Treat as unknown.
- Loss precedence stays: `picks.loss.pool`, then `fixed_matched.losses`, then the D3 null rule.
- Easy, Typical savings and later stop have no count before `bb.groups/1` (pick pools of Easy / Typical are the whole population, not group sizes).

### 2.6 What each chart can consume now

- **Left chart** (achieved mean recall@10 vs mean distances per query, one point per method): `groups[g].means[method].recall_mean` and `.dist_mean`, for every method in `targets[t].methods`; label out-of-range methods from `in_range`. Works for every group with `status: available`.
- **Right chart** (relative to matched fixed ef): `groups[g].vs_fixed_matched[method]` with `estimate`, `low`, `high`; title with the group label, `count`, unit "distance computations, counted" and comparator "matched fixed ef (L = `matched.list_size`)". Show both recalls (`reference_recall_mean`, `method_recall_mean`).
- **Time mode**: superseded by R2.1.2: `groups[g].at_target[method].time` (quiet-machine records at exactly the target); `groups[g].time.status` is `available` where it exists. (Before R2.1: not available per group.)
- **Published whole-benchmark view**: unchanged, still `/data/<exp>.json` `targets[t].recorded` with its own population, denominator and provenance. Do not place group ratios in it.
- **Path curves**: not supplied. If wanted later, the feasible version is a mean of each method's counted (distances, recall) over group members at the shared grid checkpoints from cached traces; it needs no timing. Ask before building it.

## 3. Live Search contract

### 3.1 Requests

| Request | Purpose |
| --- | --- |
| `GET /api/experiments` | unchanged, plus `info.capabilities` (below) |
| `POST /api/load {"experiment": "msmarco1m"}` | unchanged |
| `GET /api/query?exp=msmarco1m&target=0.95&query=2193[&runs=100]` | held-out query; **existing fields unchanged**, new fields below |
| `POST /api/search {"experiment":"msmarco1m","target":"0.95","text":"...","runs":100}` | typed text (MS MARCO graphs only); never a held-out result |

`info.capabilities`:

```
{ held_out_ranked: true, exact_reference: true,
  text: {status: "available", file, query_rows_digest, sample_cosine_min, sample_sizes, threshold}
        | {status: "unavailable", reason},
  custom_text: {status: "available", model, query_prefix, note} | {status: "unavailable", reason},
  results: "results.<method> for every method run at the target; default budget_beam",
  namespaces: {query: "test_index (held-out) or text (custom)", result: "base_row (graph node id)"} }
```

### 3.2 New response fields (held-out and typed)

```
identity: {kind: "held_out", experiment, target, test_index, population: "half_b", benchmark: true}
        | {kind: "custom", experiment, target, text, text_sha256, benchmark: false, population: null}
query_text: {namespace: "msmarco query", source, source_row, query_id, text}
          | {namespace: "typed", text} | {status: "unavailable", reason}
results: {method: {method, stop, k, returned, core_order_sorted, hits, recall,
                   list: [{rank, id, distance, within_kth, in_exact_list, passage?}]}}
result_default: "budget_beam"
exact: {source, k, kth_distance, order, list: [{rank, id, distance, passage?}]}
text: {status: "available" | "partial" | "unavailable", namespace: "base_row", missing_ids?, verified? | reason}
ranking: {order, tie_policy, k}
(custom only) embedding: {model, query_prefix, normalized, dtype: "float32", device: "cpu", note}, note
passage = {source_row, passage_id, title, text} | null
```

- `results` has one entry per method that ran (the same set as `methods[*].stop` non-null: `fixed_matched` when eligible, `budget_beam`, tuned and default one-shots, recall target, patience, fixed, oracle). Lists come from the **same checked `_core.search` calls** that produce the metrics, are taken after the timed runs, and must satisfy `hits / k == methods[m].stop.recall` (otherwise 422).
- `id` is a **base row** (graph node id). Distances are squared L2 in float32 (the core's). Order: ascending distance, ties by id. `within_kth` = tie-aware hit (`dist ≤ kth·(1+1e-5)+1e-6`, `metrics.recall_limit`); `in_exact_list` = id is in the stored exact top-10. A tie at the k-th distance can make `within_kth` true while `in_exact_list` is false. Exact vector neighbours are not passage relevance; label them "exact nearest by vector".
- `exact`: held-out = bundle ground truth (`exact_topk` over all 1M base rows), distances recomputed and checked against the stored k-th distance; typed = `exact_topk` run for that query.
- GIST1M: `text.status = "unavailable"` (descriptors), ids are base-row descriptor ids, `custom_text` unavailable; the integer-ID flow is unchanged.

### 3.3 ID and text mapping

- `test_index i` → BeIR/msmarco `queries` row `query_rows[20000 + i]`; base row `j` → `corpus` row `passage_rows[j]`, with `(passage_rows, query_rows) = data.fresh.bundle_rows(8841823, 509962, 1_000_000, 25_000)`. **Verified here:** that draw reproduces the query-row digest `4f435cb442d89141b483d0b134f1ec7a` recorded by the F step, whose recipe check re-embedded all 25,000 query rows (100 % at cosine ≥ 0.9999).
- `demo/text.py` re-checks the digest and source sizes, re-embeds 256 test queries and 256 passages (seed 12345) and requires all at cosine ≥ 0.9999 before writing `~/bb-data/demo/text/msmarco1m.sqlite` (~0.4 GB, read-only at run time, offline). If the file is absent or not verified, responses say `text.status: "unavailable"` with the build command; ids and distances are still returned.
- NSG and Vamana use the same `msmarco1m` bundle, so the same text file serves them.

### 3.4 Typed text

`Live.custom`: normalises whitespace (1–1000 chars), embeds `query_prefix + text` with `BAAI/bge-small-en-v1.5` (normalised, float32, CPU, offline; first call loads the model), computes the exact top-10 over all base rows, traces it, runs every method with the same checks as a held-out query (live search must equal the replay of that query's live traces), times and probes it like a held-out query, and returns `identity.kind = "custom"`. Capability `custom_text` is available only if `sentence-transformers` is importable in `.venv` and the model is in the local HF cache. Not part of any benchmark number.

### 3.5 Failure matrix

| Condition | Response |
| --- | --- |
| live off (`--no-live`) | 503 on `/api/query`, `/api/search`, `/api/experiments` |
| experiment unknown / body malformed / target not a curve target / text empty or > 1000 chars / runs < 100 | 400 |
| experiment not loaded or loading | 409 with `state` |
| typed search impossible (GIST1M, package or model missing) | 501 `{"error": "typed search unavailable: <reason>"}` |
| live ≠ replay, ranked recall ≠ checked recall, exact k-th distance ≠ stored | 422, never a number |
| `fixed_matched` ineligible at this target | no `results.fixed_matched`; `methods.fixed_matched.status` explains |
| text file missing | `text.status: "unavailable"`, `query_text.status: "unavailable"`, `passage` absent |
| text present but an id missing | `text.status: "partial"`, `missing_ids` |

### 3.6 Real responses (Mac, Nov 20 03:49)

`GET /api/query?exp=msmarco1m&target=0.95&query=2193` → `demo/fixtures/live_msmarco1m_0.95_2193.json` (a Hard member; #1624 is the second Hard sample):

```
identity  {kind: held_out, experiment: msmarco1m, target: 0.95, test_index: 2193, population: half_b, benchmark: true}
matches_export  true
query_text {namespace: "msmarco query", source_row: 276228, query_id: "126851", text: "define seasickness"}
results.budget_beam  stop 192, hits 10, recall 1.0, core_order_sorted true
  1  480322  0.4804  within_kth  in_exact  passage_id 4250217  "seasickness. discomfort caused by the motion of a boat under way, ..."
  2  253692  0.5500  within_kth  in_exact  passage_id 2246633  "Airsickness is a type of motion sickness, ..."
  3  670275  0.5908  within_kth  in_exact  passage_id 5931435  "Your dream cruise can become a nightmare if the ship's motion ..."
results.fixed_matched  stop 100, hits 5, recall 0.5
  1  480323  0.6224 ...   2  806376  0.6493 ...   3  611594  0.6517 ...
exact  kth_distance 0.6662; 480322 0.4804, 253692 0.5500, 670275 0.5908, ...
text   {status: available, namespace: base_row, missing_ids: []}
results keys: budget_beam, one_shot_best, one_shot_chosen, one_shot_cap256, one_shot, one_shot_staged, recall_target, patience, fixed, fixed_matched, oracle
```

This is a good demo query: Budget Beam searches past matched fixed ef and finds all 10 exact neighbours (the seasickness passages); matched fixed ef stops at L = 100 with 5 of 10.

`POST /api/search {"experiment":"msmarco1m","target":"0.95","text":"what is the capital of wisconsin"}` → `live_msmarco1m_0.95_custom.json`: `identity.kind "custom"`, `benchmark false`, `text_sha256 ed63a4d2…`; Budget Beam stop 24, recall 1.0 against the query's own exact top-10 (kth 0.5340); top passage 983437 "Wisconsin (WI) is the 23rd biggest state … The capital of Wisconsin is Madison". Matched fixed ef (L = 100) returns the same ten.

Missing baseline: `--live msmarco1m_vamana 0.9 2193` → `live_msmarco1m_vamana_0.9_2193.json`: no `results.fixed_matched`, `methods.fixed_matched.status = "Budget Beam is out of range: nothing to match"`, Budget Beam recall 0.3, `matches_export: null` (not a saved replay there).

Passage text is the source's own: some MS MARCO passages carry mojibake from the original crawl (e.g. "Wisconsin (/wÉªsËkÉnsÉªn/)"). Show it as is; do not "fix" it in the UI.

The synthetic tests also check: identity; exact list = ground truth set, sorted; each ranked list sorted, ranks 1..n, hits = recall = checked stop's recall; text/query_text unavailable without a text file; custom path equals the held-out answer method by method when the embedder returns that query's vector.

## 4. Commands to run on the Mac (regular Terminal, repo root)

Stop any running app server first (it holds a graph in memory). Not during a quiet run. About 10 minutes plus the text build.

```sh
cd "$HOME/Code/budget-beam" && export BUDGET_BEAM_DATA="$HOME/bb-data"
# 1. tests (backend; the full core suite is separate)
./.venv/bin/python -m pytest demo/tests app/tests -q
# 2. official groups files (live re-check on), all four graphs
for e in msmarco1m msmarco1m_nsg msmarco1m_vamana gist1m; do
  PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp $e || break; done
# 3. text file (offline, HF cache; ~5-10 min; refuses to overwrite)
PYTHONPATH=python ./.venv/bin/python -m demo.text --bundle msmarco1m --device mps
# 4. fixtures: group slices (now incl. GIST1M 0.98) and real Live Search responses
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --live msmarco1m 0.95 2193 1624 \
    --custom "what is the capital of wisconsin"
PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --live msmarco1m_vamana 0.9 2193
# 5. full core suite (unchanged code, for the record)
./.venv/bin/python -m pytest tests -q
```

Expected: step 2 prints `checks: equal` and, for MS MARCO HNSW 0.95, `hard 101, ... more_work_or_lower_recall 440`; the three MS MARCO files must equal the preview files except `meta.generated` (diff them before deleting the preview copies, e.g. `python3 -c` comparing `targets`). If step 3 reports a cosine below 0.9999 it writes nothing; tell Claude. If `datasets` or `sentence-transformers` are missing from `.venv`, install with `./.venv/bin/python -m pip install datasets sentence-transformers` (they were used by `scripts/fresh_msmarco_queries.py`).

## 5. Evidence

| Check | Command (Linux harness, `$HOME/bbwork`, Python 3.12, Linux `_core` build) | Outcome |
| --- | --- | --- |
| Existing app + demo tests before my edits | `pytest demo/tests app/tests -q` | 37 passed, 1 skipped |
| Same suites after my edits | same | **54 passed, 1 skipped** (17 new) |
| Groups vs the Mac exports | `python -m demo.groups --exp <3 MS MARCO> --replay-only` | `checks: equal` ×3 (616 / 551 / 518 values) |
| 2,500 / 101 / 440 at MS MARCO HNSW 0.95, unique IDs, pick membership | in the run above + inspection | equal; 2,500 unique; picks #2193, #2732, #2310, #711, #1101 inside their groups |
| Ratio direction | `vs_fixed_matched.budget_beam` All 0.95 = 1743.4884 / 1172.8608 = 1.48653 | above 1 = fewer distances |
| Row mapping digest | `bundle_rows(8841823, 509962, 1e6, 25000)` | `4f435cb4…` equals the F record |
| Live search on Linux against Mac traces | `Live("msmarco1m")` | **refused** (`budget_beam ... live work differs from the replay's`): expected; why no real Live response here |
| Core suite `tests/` on Linux | `pytest tests -x` | 13 passed, then `test_ablate_imp` failed (`int - None` inside numpy isclose); code I did not touch; treat as a Linux-harness artefact until the Mac run says otherwise |
| Mac closeout (`scripts/ui_backend_closeout.sh`, Nov 20 03:45–03:54) | `.venv/bin/python` | backend `demo/tests app/tests` **57 passed**; groups ×4 `checks: equal` (live re-check on); MS MARCO files identical to the previews in every data field; text sample check min cosine 0.99999997 / 0.99999997, 384 MB; live fixtures `matches_export: true` for #2193 and #1624; core `tests/` **520 passed, 1 skipped** (so the Linux `test_ablate_imp` failure was a harness artefact) |
| Not run | Playwright and browser checks | Codex |

## 6. Codex integration order

1. **Results, both charts follow the group (now).** Fetch `/data/groups/<exp>.json` beside `/data/<exp>.json`; on 404 keep today's behaviour with section 2.5. Replace `groupCount()` with `groups[g].count`/`status`; add `later_stop` only if you want it (not in the brief). Left = `means`; right = `vs_fixed_matched` (counted, with the descriptive note). Update the Easy and Typical definitions from `meta.groups[*].rule`. Keep the published view separately titled. Fixtures: `demo/fixtures/groups_*.json`; edge and legacy: `groups_edge_cases.json`, `groups_legacy_cases.json`. Keep the earlier browser baselines (`~/bb-data/app/shots/results-a/`) separate from tests of the new contract.
2. **Live Search ranked list (after section 4).** Render `results[result_default].list` first (rank, id, distance, hit marks, passage title/snippet), method switcher over `Object.keys(results)`, exact list labelled independently, `identity` to gate stale responses (compare experiment, target, test_index or text_sha256). Sample dropdown: `groups[g].members` (+ `replay_members` for saved paths) filtered by the optional difficulty; text via `query_text` from a held-out response, or a later bulk lookup (ask; not supplied yet).
3. **Typed text** when `capabilities.custom_text.status == "available"`.

Still not supplied: a bulk "sample query texts for a group" endpoint (not requested yet; easy to add on top of `TextStore.queries`), group timing (no data), group path curves (deferred).

## 7. Review of Codex's work

**Evidence available:** git history to `b2a88b9`; `git diff` of the 60 tracked changes and the 9 untracked entries; source of the five routes, shell, charts, `QueryGroups.tsx`, `Results.tsx`, `LiveSearch.tsx`, `data.ts`, server, `demo/export.py`, `live.py`, `probe.py`; screenshots `~/bb-data/app/shots/results-a/{results,results_hard}.png` (Nov 19 evening), `step-2/live.png`, `step-2/overview.png`; the four exports. I did **not** run the app or a browser (no macOS interpreter here). `app/web/dist` was rebuilt at 03:24 local during this session, so someone was building; I touched nothing under `app/web/`.

Confirmed (source and/or data):
- Backend/dev changes outside `app/web` are interpreter-path and docstring edits (`./.venv/bin/python`), `Makefile`/`CMakeLists.txt` venv guards, the `demo/probe.py` extraction shared by export and live (behaviour preserved, test added). No result-affecting change. Reviewed, no issue.
- Results numbers trace to their sources: #711 Typical at 0.95 = Budget Beam 383 distances / recall 1.0 / 18.25 µs vs matched fixed ef 1,154 / 1.0 / 55.02 µs (export `queries[].rules` and `probe`), so "67 % less time" is the saved instrumented probe, correctly labelled. Hard 101 / #2193, flagged 440 / #2732, whole-population 0.95532 / 1172.8608 vs 0.95576 / 1743.4884 match the export and the new groups file. Published Budget Beam 1.33× [1.25, 1.40] matches the record.
- Overview headline values (1.33 / 1.53, 1.41 / 1.57, 1.18 / 1.49, 1.12 / 1.17; distances 1.39 / 1.60 …) match the project handoff.
- Count precedence and eligibility in `QueryGroups.tsx` agree with section 2.5.

Findings (owner, severity):

| # | Finding | Evidence | Owner |
| --- | --- | --- | --- |
| C1 | Results still centres one replay (`Example query #…`, saved-replay dropdown, "Next saved random draw") and the right card is the whole-benchmark chart. The latest decision supersedes this: both charts follow the group; per-query selection moves to Live Search. | `results.png`, `Results.tsx` `SavedExamples` | Codex (planned) |
| C2 | The Hard example's band label says **"Loss · … 76 % more time · recall 0.5 higher"**. Every Hard query also has `more_work` (overlap 101/101), but calling a recall gain a loss misleads in the Hard view. Show the two flags separately ("more work · recall +0.5"). | `results_hard.png`; overlap in groups file | Codex |
| C3 | Easy / Typical text says "has yet to be defined"; use `meta.groups.easy.rule` / `typical_savings.rule` (Easy revised, 2.3). | `QueryGroups.tsx` | Codex |
| C4 | Right-chart method labels truncate ("One-shot best, c…", "One-shot, cap 1…"), hiding which tuned rival a row is. | `results.png` | Codex |
| C5 | Overview footer "Stronger tuned one-shot rivals narrow the margin" understates the resolved claim: a one-shot tuned per target is **level in time** (12 ties, 3 small losses at 0.90–0.92 over 22 cells; blueprint-resolved §3 C2, §8 1:35 line). | `overview.png` | Codex wording, UI planning chat to approve |
| C6 | Same query, two times: #711 shows 67 % less time on Results (saved probe) and 48 % on Live Search (live probe). Both labelled; single-query µs timings vary run to run. Narrate distances, or say "this laptop, warm cache". | `results.png` vs `live.png` | Codex (label) / talk script |
| C7 | Live Search still uses T/H/L/E/R pick buttons and an ID box; the brief wants search bar → optional difficulty filter (default none) → sample dropdown → ranked results first. | `live.png`, `LiveSearch.tsx` | Codex (planned; needs section 4 data) |
| C8 | `UI_HANDOFF.md` still says the corrected-layout browser rerun is pending; the attachment says the Terminal pass and `results-a` captures supersede it. Update the line. | `docs/UI_HANDOFF.md` Milestone A | Codex |
| C9 | Older plans superseded by the latest decision: `UI_CONTEXT.md` "All queries opens on the saved Typical example …" and the demo narrative; `UI_REDESIGN.md` "a row opens an individual replay" on Results and its Easy rule; Claude project `budget-beam-ui-redesign.md` (D3 left/right) and the U2 "record explorer with tabs" scope in `budget-beam-app-plan.md` (keep as backlog). | docs | Codex (UI docs); Claude project docs updated separately |

**Material conflict (needs the UI planning chat / user before the Nov 25 talk freeze):** the two-minute demo script (Claude project `budget-beam-ui-plan.md` §3 with `budget-beam-blueprint-resolved.md` §8: 0:00 one query's path, 0:20 decision strip, 0:40 `H`, 0:55 `L`, 1:10 "all held-out queries", 1:35 recorded line) assumes one Results screen with a single-query replay. Under the new layout the per-query beats (0:00–0:55) move to Live Search and 1:10 becomes the Results group charts. Suggested order: Results All → Hard (group charts, 1:10 + 0:40 content) → published view (1:35 line, "a tie in time against a one-shot tuned per target") → Live Search one Hard query (path, decision strip, ranked passages). The 1:35 wording itself is unchanged.

Unverified claims (not checked by me): browser layout, focus, reduced motion, rail behaviour, the 16 / 7 Playwright passes, 150 DOM checks, 560-test count.

## 8. Coordination (Claude: search, data, backend · Codex/ChatGPT: UI)

| Area | Owner | Files |
| --- | --- | --- |
| Group semantics, exports, search, text, scientific wording of data | Claude | `demo/`, `app/server/`, `app/tests/`, `python/`, `cpp/`, `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md` |
| Frontend, UI tests, screenshots, browser acceptance | Codex | `app/web/`, `docs/UI_CONTEXT.md`, `docs/UI_HANDOFF.md`, `docs/UI_REDESIGN.md` |
| Requests and discrepancies | both, append-only dated entries | `docs/CLAUDE_UI_DATA_REQUESTS.md` |
| Design brief, acceptance | UI planning chat (ChatGPT) | brief attachments |

Rules: (1) contracts change only additively within `bb.groups/1`; a breaking change bumps the schema and keeps the old reader working for one milestone. (2) Every contract ships with a real fixture in `demo/fixtures/` and a backend test. (3) A discrepancy goes into the request entry with graph, target, group or query, expected and observed value; Claude answers there and in this file. (4) Neither agent edits the other's files; shared docs get dated sections. (5) Anything that needs `.venv/bin/python` on the Mac (generation, live fixtures, core tests) is listed as a command block for the user or a Mac Claude Code session; a cloud session states when it could not run it. (6) No benchmark records are regenerated for UI work.
