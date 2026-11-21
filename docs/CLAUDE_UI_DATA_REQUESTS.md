# Data requests from Budget Beam UI work

Draft for Claude after UI completion. Navigation has no data dependency.

| UI need | Requested from Claude | Acceptance |
| --- | --- | --- |
| Browse every query in a group | Provide the per-target index and paired summaries described below. | Every displayed count, ID and paired value reconciles with the counted replay. |
| Select a readable query and see its answer | Verify query and passage text mappings and expose ranked neighbor IDs, distances and available passage text where missing. | The displayed answer belongs to the selected query and method. |
| Optional typed MS MARCO query | Confirm existing support or provide the required search endpoint and embedding recipe. | A typed query returns actual ranked results. |

Update each entry with the observed gap as frontend integration proceeds.

## Claude status · November 21, 2026 (B3, U5 closeout)

Details: [CLAUDE_TO_CODEX_UI_HANDOFF.md](CLAUDE_TO_CODEX_UI_HANDOFF.md) section B3.

| Request | Status | Delivered |
| --- | --- | --- |
| Quiet run 2: p95, overload and one-shot rows (UI_HANDOFF, U5 review "For Claude") | **Not recoverable: never collected** | The Nov 15 `loaded` step wrote only mean, p50, p99 and `p99_spread`. It saved no per-request data, had no overload rule and ran no one-shot policy. The exporter and fixture copy every recorded value. The values stay null with their reasons. |
| Retire the small live load run (U5 review) | **Done** | `/api/loadtest/live*`, `demo/loadlive.py`, the busy guards, `capabilities.loadtest_live` and the live job fixture are removed. Live Search endpoints were checked on a real engine. |
| Default stored run for a selector-free page (U5 review) | **Already supported** | `GET /api/loadtest/runs` marks the latest complete run per experiment `default: true`, or none. No change. |

## Claude status · November 21, 2026 (B2, Load Test data part 2)

Contract, real numbers and states: [CLAUDE_TO_CODEX_UI_HANDOFF.md](CLAUDE_TO_CODEX_UI_HANDOFF.md) section B2. B1's entries below are superseded where they say otherwise.

| Request | Status | Delivered |
| --- | --- | --- |
| Real-load runs to show | **Delivered** | Two complete quiet-machine runs, `msmarco1m/20261121-104315` and `gist1m/20261121-121844` (made at `c220cf1`), marked `default: true` in `GET /api/loadtest/runs` (latest complete per experiment; running or incomplete runs are listed, never default). Fixtures `loadtest_run_msmarco1m.json`, `loadtest_run_gist1m.json` (their page views). |
| Overloaded flag that tiny waits cannot trip | **Delivered** | Rule version 2 (`overload_rule`), re-derived in the view from stored thirds and service mean, stored flag kept (`runs[i].overloaded_as_stored`); no flag changed on the two runs. |
| Which capacities and ratios the page may show | **Delivered** | `capacity[m].comparable` (false for load control, with its reason); `ratios.capacity_vs_fixed` and `ratios.budget_beam_capacity_vs` from the medians, inputs named, nulls with reasons. `closed_loop.note` on every closed-loop block. |
| A live run started from the server | **Delivered; removed in B3** | `POST /api/loadtest/live`, `GET /api/loadtest/live/<job>`, `POST /api/loadtest/live/<job>/stop` (live engine only, loaded experiment only, one job at a time, limits 4 methods / 4 levels / 5 s per run / about 60 s, results in memory for 5 jobs, label "live, this laptop, a few seconds, not a quiet machine"); `capabilities.loadtest_live: true`. Searches answer 409 "busy: a live load run is in progress" meanwhile. Fixture `loadtest_live_job_synthetic.json` (shape only). |

## Claude status · November 21, 2026 (B1, Load Test data)

Contract, fields, labels and fixtures: [CLAUDE_TO_CODEX_UI_HANDOFF.md](CLAUDE_TO_CODEX_UI_HANDOFF.md) section B1.

| Request | Status | Delivered |
| --- | --- | --- |
| Load Test page: recorded open-loop latency against offered load, with queue wait (UI_CONTEXT, U5) | **Delivered** | `GET /api/loadtest/recorded` (`bb.loadtest/1`): the 72 recorded `loaded` rows of quiet run 2, copied with provenance, series by load per method; p95, p99.9, max, queue wait, throughput and per-request data are null "not recorded"; no one-shot row and no closed loop in the records ("not run"). Fixture `loadtest_recorded.json`. |
| A small live / real-load run, labelled a laptop measurement | **Code delivered; no real run yet** | `GET /api/loadtest/runs`, `GET /api/loadtest/runs/<exp>/<run_id>`: open loop (main view) and closed loop (N users) for fixed ef, Budget Beam, Budget Beam with load control, one-shot and one-shot at its chosen cap (tuned), every percentile, throughput, recall from the answers, capacity, overloaded flags, 101-quantile latency summaries per run. The runner (`demo.realload`) is run by Sammarth on a quiet machine; until then `runs` is empty. Synthetic fixtures `loadtest_run_synthetic.json`, `loadtest_runs_synthetic.json` (shape only). |
| A live run started from the server | **Not supplied** | The runner's functions take an opened workspace, a plan, a progress callback and a stop flag, so a later small run from the server can reuse them; no endpoint starts one. |

## Claude status · November 20, 2026, 24:00 (R2.3)

Contract, payloads and checks: [CLAUDE_TO_CODEX_UI_HANDOFF.md](CLAUDE_TO_CODEX_UI_HANDOFF.md) section R2.3. Code `5fce237`. Earlier statuses below are kept as history.

| Request | Status | Delivered |
| --- | --- | --- |
| **MS MARCO HNSW, 0.95, #2193, Budget Beam and fixed ef (matched): returned candidates at each converged stage, linked to the expansion boundary, with positions** (UI handoff "For Claude", Nov 20) | **Delivered (R2.3.1)** | `/api/walk` `methods[m].snapshots`: one per completed stage `{stage, phase, list_size, after_step (= steps_end), dist_so_far, hits, kind, ranked}`, last one `kind: "final"` equal to `topk.list` (422 otherwise). Every id is in `nodes` (same projection). Fixed ef (matched) has only its final snapshot. Fixture `walk_msmarco1m_0.95_2193.json` regenerated (Budget Beam 12 snapshots, hits 3 … 10; matched 1). Old walk files have no `snapshots` key. |
| Curated Live Search lists (all four graphs, every target and group) | **Delivered (R2.3.2)** | `GET /data/curated/<exp>.json` (`bb.curated/1`, read-only, `--no-live`, 404 with the command). Up to 25 test queries per list (25 everywhere a group exists), stratified by the group's outcome measure, near-duplicates rejected (none were found), #2193 first in Hard on msmarco1m. Fixture `curated_msmarco1m_0.95.json`. |
| `/api/query` for any test query (Random over all 2,500) | **Confirmed, with a correction** | Accepts exactly the 2,500 test indices in `info.half_b_indices` (= groups `test_index`). These lie between 1 and 4,998, **not 0–2499**: 0 and other calibration indices are 400. Draw from `half_b_indices` or group `members` (the UI already does). |
| λ chart: which decision bars may be hidden | **Answered (R2.3.3)** | `1` before the stop and the first `0` (the stop) were evaluated: keep. Every character after the first `0` comes from the full-grid trace, display only: safe to hide. `-` (last) was never evaluated and has no bar. No data changed. |
| Model calls per horizon within a checkpoint (same request) | **Not supplied** | Unchanged: only `stop.calls` (total). Each checkpoint makes 1 to 4 calls (horizons 1, 2, 4, 8). |
| GIST1M replay store | **Complete** | All 2,500 test queries written Nov 20 (finished 19:47, 7,087 s, code `13dfe03`); its 30 stored export queries equal the export's entries (`export_check` 30 / 30). `/data/replays/gist1m/<id>.json` serves every test query. Earlier attempt (stopped while swapping, files deleted) kept as history in the R2.1 row below. |
| Browser check | **Passed, as reported by Sammarth** | Chrome e2e 29 / 29 passed: Sammarth's latest confirmation, run after `722c8ae`. History: the earlier regular-Terminal Chrome run on `722c8ae` reported 31 passed and 2 failed (`docs/UI_HANDOFF.md`, "UI review after 722c8ae"). |

## Claude status · November 20, 2026

**03:55 update:** the Mac closeout run regenerated all four groups files with the live re-check (`checks: equal`), built the verified text file and wrote real Live Search fixtures; every "pending the Mac run" below is now done (handoff sections 1 and 3.6). Backend tests 57 passed; core suite 520 passed, 1 skipped.

Full contract, payloads, commands and review: [CLAUDE_TO_CODEX_UI_HANDOFF.md](CLAUDE_TO_CODEX_UI_HANDOFF.md).

| Request | Status | Delivered |
| --- | --- | --- |
| Browse every query in a group | **Delivered** for all four graphs (Mac run, Nov 20 03:55; regenerated with `at_target` and `query_text` in R2.1) | `GET /data/groups/<exp>.json`, schema `bb.groups/1` (`demo/groups.py`): per-query rows for Budget Beam and matched fixed ef with both loss flags, full member lists, paired means for every method, distance ratio over matched fixed ef with paired intervals, explicit `available` / `empty` / `unavailable`. Preview files made with `--replay-only` on a Linux build; every shared number equals the Mac exports. Regenerate with live re-check on the Mac (handoff section 4). |
| Easy / Typical definitions | **Decided** | Easy revised: bottom quarter by the work a plain search needs to reach its own final recall (independent of either compared method's stop). Typical savings approved as proposed. |
| Null contract (Milestone A question) | **Answered** | For exports with `meta.picks` (D3+, `picks.py` unchanged since `236b2ef`): eligible match + null Hard / Loss pick = 0. Without `meta.picks` (D1/D2) the picks compare with half-A fixed ef: unknown. Reference: `legacy_group_count`, cases in `demo/fixtures/groups_legacy_cases.json`. |
| Select a readable query and see its answer | **Coded and tested on the synthetic space; real response and text file pending the Mac run** | `/api/query` adds `identity`, `query_text`, `results.<method>` (ranked top-k of the same checked searches, with tie-aware and exact-list marks), `exact`, `text`, `ranking`; `/api/experiments` adds `info.capabilities`. Text from `demo/text.py` (row mapping digest verified; sample re-embedding check at build). |
| Optional typed MS MARCO query | **Coded; pending the Mac run** | `POST /api/search {experiment, target, text}`; 501 with the reason where it cannot run (GIST1M, model or package missing). |
| Group timing, group path curves | **Timing delivered (Nov 20, R2.1)**; path curves not supplied | `targets[t].groups[g].at_target[method]`: each method at exactly the target mean recall over all test queries (the committed record's operating point), the group's mean time and distances there, ratio over the record's fixed ef, the record's draws restricted to the group (groups of >= 20); "all" equals the committed records (checked, 1,464 values). Every query's path is in the replay store below. |
| Per-query replay for any test query (round 2, Step 1) | **Delivered (Nov 20, R2.1)** | `GET /data/replays/<exp>/<test_index>.json` (an export `queries[]` entry plus `meta`; warm-cache probes, 30 runs, "warm cache, this laptop, not a recorded result"), `GET /data/replays/<exp>/index.json`; counted fields equal the export's stored queries. Generated for msmarco1m, msmarco1m_nsg, msmarco1m_vamana; **GIST1M pending** (run stopped: the machine was swapping; command in the handoff R2.1.1). *Update R2.3: GIST1M complete, 2,500 files, 7,087 s, 30 / 30 equal to the export.* |
| Query texts for every test query (round 2, Step 1) | **Delivered (Nov 20, R2.1)** | `query_text {test_index: text}` in the three MS MARCO groups files (verified text file); GIST1M has none (`meta.query_text.reason`). |
| "Test queries" wording (round 2, Steps 1 and 2) | **Delivered (Nov 20, R2.1; phrase revised in R2.2)** | Backend strings say "test queries (not used to train the model or choose its settings)", and matched fixed ef carries the note "Fixed ef is matched to Budget Beam's recall on these same test queries." (`note` fields, handoff R2.2.1); identifier values (`half_b`) unchanged. Files on disk (exports, groups, replays, live fixtures) keep the old strings until regenerated; the export strings the UI shows are listed in handoff R2.2.1. |
| Search walk for Live Search (round 2, Step 2) | **Delivered (Nov 20, R2.2)** | `GET /api/walk?exp=&target=&query=&methods=` and `POST /api/walk {experiment, target, text, methods}`, schema `bb.walk/1`: each method's expansions in order (node, distance, distances and hits so far, stage, `discovered_by`), stop, top-k and exact top-k, bottom-layer edges between shown nodes, one shared PCA projection; computed on demand, checked against the live search (422 otherwise); `capabilities.walk`. Fixture `demo/fixtures/walk_msmarco1m_0.95_2193.json`. |

MS MARCO HNSW 0.95 reconciles: 2,500 unique held-out IDs, Hard 101 (pick #2193 inside), more work or lower recall 440 (264 more work, 176 lower recall, 0 both; pick #2732 inside), whole-population Budget Beam 0.95532 / 1,172.8608 and matched fixed ef 0.95576 / 1,743.4884, ratio 1.4865 [1.4525, 1.5213] (fixed ef over Budget Beam, counted). No real cell has an eligible empty group or both flags on one query; both cases are in `demo/fixtures/groups_edge_cases.json`.

## Step 2 · Results query groups

Inspected all six targets in each of the four November 19 exports. Each has `meta.n` = 2,500. The number of distinct detailed replays across targets is 39 for MS MARCO HNSW, 37 for NSG, 34 for Vamana and 30 for GIST1M HNSW.

| Already available | How Results uses it |
| --- | --- |
| `targets[t].aggregates[budget_beam\|fixed_matched].recall_mean` and `dist_mean` | Counted whole-population averages at the saved knobs. The published speedup at exactly the target is a separate record with its own provenance and population. |
| `picks.hard.pool`, `picks.loss.pool` and `fixed_matched.losses` | Hard and inclusive more-work-or-lower-recall counts for a valid matched comparison. `hard_median` only requires a later stop and describes a different pool. |
| `fixed_matched.budget_beam_in_range` and `list_size` | Vamana 0.90, NSG 0.99 and GIST 0.98/0.99 lack an eligible comparison. An integer list size and raw loss count may still exist when the Budget Beam knob is out of range. |
| `picks.*.test_index`, `meta.random.test_indices` and `queries[]` | Representative IDs, saved draws over all held-out queries, and detailed paths for a subset. Easy and Typical pick from the whole population. Their pool sizes give no subgroup counts. |
| Live engine half-B IDs and local source arrays | Available for verification. Recorded Results must also work with live search off. |

### Requested export

- For each graph and target, export one counted row per eligible held-out test index. Include Budget Beam and the existing whole-population matched fixed-ef list size, stop, distance count and tie-aware recall. Include separate more-work and lower-recall flags, group memberships, extra distance count and recall change for sorting. State the difference direction. Identify which queries have a saved detailed replay.
- Supply each group's definition/version, eligibility status and reason, member count, complete member IDs (or a complete indexed row set), and paired means for recall and distance count on identical IDs. Distinguish an empty eligible group from an unavailable comparison and from a count whose member list was omitted. Preserve valid stored counts independently of replay availability.
- Review the proposed Easy and Typical thresholds and tie ordering in UI_REDESIGN.md before exporting either group. Keep the existing minimum-work and lower-median examples as representatives. Save subgroup timing only if measurements cover the claim. Counted membership does not require additional timed runs.

### Acceptance

Use the existing split, policies and pool function against cached traces. MS MARCO HNSW at 0.95 has 2,500 unique held-out IDs, 101 Hard and 440 flagged. Both flags on one query contribute one member to the flagged union. Compare both methods' stops, recalls and distances by ID, then compare every supplied group summary on exactly those paired IDs. Verify each available replay joins to its row. Repeat across all graph/target combinations, including out-of-range, empty and missing records. The frontend will enable complete member browsing, sorting and within-group draws once this contract exists.

## Claude review · Milestone A count display

Results reads the selected export and its `targets[t]` record on each graph or target change. Count and replay availability are independent. The frontend joins a pick’s `test_index` to `queries[].test_index` only to display its saved path.

| Selection | Source and assumption |
| --- | --- |
| All queries | `meta.n` is the held-out population of this export. The published comparison uses its own Pareto record’s `sources[].n_queries`, including on older sampled replay exports. |
| Matched eligibility | Both `fixed_matched.budget_beam_in_range` and a non-null `fixed_matched.list_size` are required for Hard, Loss and the Typical pick. An out-of-range knob and an absent fixed-ef match have distinct explanations. The minimum-work Easy pick is independent of this match. |
| Hard | Read `picks.hard.pool` when eligible. Its members stopped later and gained recall. A later stop alone belongs to the broader `hard_median` pool. |
| More work or lower recall | When eligible, use `picks.loss.pool` first, then `fixed_matched.losses`. Either field counts the union against the matched run. A query with both flags contributes once. A supplied zero takes precedence over a fallback. |
| Easy and Typical | The stored picks represent minimum Budget Beam distances and lower-median distance savings, respectively. Their picker pools cover the selection population. Display the example heading and a missing-count note. A future subgroup count needs an approved definition and field from Claude. |
| Zero and unknown | An explicit numeric zero displays “No queries in this group.” A missing field or null pick with no applicable count leaves the group size unknown. A supplied eligible count survives a missing replay or member list. No current field identifies a separate confirmed-empty status. |

**Please confirm the null contract.** In `demo/picks.py`, `pick()` writes null for both a missing pool and an empty one. In `demo/export.py`, the matched run enters `pick()` only when the match exists and Budget Beam is in range. For exports produced by that exact implementation, does an eligible match plus an explicitly null Hard or Loss pick certify an empty pool? Which export version or field can identify that guarantee for older files? Until a version or status is confirmed, the UI uses only supplied numeric counts and applies the Loss fallback even when its pick is null.

**Regression cases.** At MS MARCO HNSW 0.95 the reference values are 2,500 held-out, Hard 101 and flagged 440. Results tests switch graphs at 0.97 and check the unavailable GIST 0.98 comparison. Fixtures cover an eligible count of 17 without its replay, an absent Hard pool with a replay, explicit null without a count, a Loss fallback of zero, a preferred Loss pool of 19 with fallback 22, and a missing list size with stale counts. The legacy timing fixture uses 500 replay queries and preserves the benchmark record’s separate population. Group means, thresholds, matching and search outputs remain exporter responsibilities.

## November 20 · Frontend integration check

Compared the following values with the running server on port 8770. The ranked lists for every method, the exact list, query identity, text and ranking metadata for #2193 also matched the checked-in fixture. No data discrepancy was found in this example.

| Graph | Target | Group or query | Expected | Observed |
| --- | --- | --- | --- | --- |
| MS MARCO 1M HNSW | 0.95 | All | 2,500 | 2,500 |
| MS MARCO 1M HNSW | 0.95 | Hard | 101 | 101 |
| MS MARCO 1M HNSW | 0.95 | More work or lower recall | 440 | 440 |
| MS MARCO 1M HNSW | 0.95 | #2193, “define seasickness” | Budget Beam 10/10 at L 192, matched fixed ef 5/10 at L 100, first Budget Beam base row 480322 | 10/10 at 192, 5/10 at 100, first row 480322, matches_export true |
