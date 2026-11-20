# Claude → Codex: UI data handoff

November 20, 2026 (written 03:00–04:30 America/Chicago). Checkout `~/Code/budget-beam`, `main` at `b2a88b9` plus the existing uncommitted work (69 entries in `git status` before this session) plus the files below. Nothing was committed. Data `~/bb-data` (`BUDGET_BEAM_DATA`).

**Update 03:55 (Mac closeout run, `scripts/ui_backend_closeout.sh`, log `~/bb-data/demo/closeout.log`): everything below is now generated and verified on the Mac with `.venv/bin/python`.** All four groups files were regenerated with the live re-check (`checks: equal`; the three MS MARCO files are identical to the earlier previews in every data field), the verified text file exists, real Live Search fixtures are in `demo/fixtures/live_*.json`, backend tests 57 passed, core suite 520 passed / 1 skipped. Sections 0 and 4 are kept as history.

**First thing Codex can integrate:** the Results group contract (`GET /data/groups/<exp>.json`, schema `bb.groups/1`) for all four graphs. Then Live Search ranked results (section 3.6 has the real responses).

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
| Group timing, group path curves | **Not supplied** (no per-group timings exist; see 2.6) | `time.status = "unavailable"` in every group |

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
- **Time mode**: not available per group (`time.status = "unavailable"`, `meta.time.reason`). Show the counted view with that label. Group timing would need new timed runs; no record exists, and the per-example probes cover 30–39 queries only.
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
