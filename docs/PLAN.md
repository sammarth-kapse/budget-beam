# Budget Beam: plan from Nov 13, 2026

Self-contained plan for whoever executes next (a person, or Claude in a fresh
session). Read `CLAUDE.md`, `docs/SCOPE.md`, `docs/DESIGN.md` first. Tasks are
small and ordered; each ends with a run on Sammarth's Mac and a results table.
Deadlines: presentation Dec 1-8, report and code Dec 9.

## State

Numbers are not copied here, where they go stale. Every result is a record under
`results/<experiment>/<step>/` (with a `table.txt` beside the JSON records, and
the commit, config and chip in each record). `docs/AUDIT.md` says what those
records can and cannot support, `docs/EVAL.md` "Where we are weaker" lists the
known weaknesses, and `docs/DECISIONS.md` the settled choices (step over jump,
distance pricing, cap optional: rows 12 to 14).

## Default configuration (use everywhere unless a task says otherwise)

`cost: distance`, no `budget_beam:` overrides (no cap, no rising price, step mode),
model 30 trees x 15 leaves, horizons 1/2/4/8, 19-stage grid, k = 10,
targets 0.95 and 0.97, `load: {workers: 7, levels: [0.5, 0.8, 0.95, 1.2, 1.5, 1.8], seconds: 15, seeds: 3, target: 0.97, load_gain: 0.5}`.

## Phase 0: housekeeping (30 min)

- **H1** Set the default configuration in `configs/msmarco1m.yaml`; commit and push everything on the Mac (results included).
- **H2** Add `docs/DECISIONS.md` rows: cold-cache timing; capacity measured at saturation; step over jump; distance over time pricing; cap is optional. Update `docs/DESIGN.md` server and timing sections to match the code.

## Phase 1: fair evaluation (do before any new comparison)

- **F1 Pareto step.** New step `pareto`: for every policy, sweep about 12 knob values covering recall 0.90-0.99; write recall, distances, expansions (offline, half B) and timed mean/p99 at each knob; also write `results/<exp>/pareto/curves.csv`. Report speedup at exactly 0.95 and 0.97 by interpolating each curve. This replaces "matched within 0.5 points".
- **F2 Per-query metrics.** Add to every table: share of queries with recall below 0.8 and below the target. DARTH optimizes per-query recall, so a fair comparison must show this beside the mean.
- Acceptance: tables on MS MARCO 1M; all `live_matches_replay` True.

## Phase 2: more graphs, one at a time

- **G0 Plumbing.** `graph: {kind: hnsw|nsg|vamana, ...}` in the config, builder dispatch in `experiments/setup.py`, one experiment name per graph (e.g. `msmarco1m_nsg`) so caches stay separate. `GraphIndex` already takes any fixed-degree adjacency with `max_level = 0`. The hnswlib reference row applies to HNSW only; make the reference optional.
- **G1 NSG (first: smallest, proves the plumbing).** `index/faiss_nsg.py`: `faiss.IndexNSGFlat(d, R)`, `add`, export `idx.nsg.get_final_graph()` (N x R int array, negative = empty), entry `idx.nsg.enterpoint`. R = 32 (pilot's value); try 64 if time. Needs `./.venv/bin/python -m pip install faiss-cpu`. Reference row: Faiss's own NSG search at the same list size.
- **G2 Vamana (DiskANN's graph), in memory.** Parameters from the DiskANN paper/library defaults: R = 64, L_build = 100, alpha = 1.2; verify against the paper before running. Route A (preferred, authors' builder): `./.venv/bin/python -m pip install diskannpy`, `build_memory_index`, parse the saved graph file into an adjacency array (check the header layout against the file size). Route B if no Apple Silicon wheel: implement Vamana in `cpp/src/vamana_builder.cpp` (random R-regular start, medoid entry, two passes with alpha 1 then 1.2, GreedySearch + RobustPrune, back-edges with per-node locks).
- For G1 and G2 run: `offline timed loaded` (+ `pareto` once F1 exists) on MS MARCO 1M. Expansions are the number to watch: on Vamana each expansion is one SSD read.
- **G3 Disk mode (decision gate after G2).** Tier 1: report I/O counts and a latency model `cpu + reads x t_read`, with `t_read` measured by random 4 KB reads on the Mac's SSD. Tier 2 (about 2 days, only if G2 looks strong): real file-backed search: PQ codes in RAM for navigation (Faiss ProductQuantizer), one `pread` per expansion with `F_NOCACHE`, exact rerank from the read vectors, beam width 2-4 as in DiskANN.

## Phase 3: authors' code (real benchmark comparison)

Within one codebase compare each method to plain HNSW in that same codebase, at the same recall, and report the ratio. Milliseconds are not comparable across codebases.

- **B0** `scripts/export_fvecs.py`: write base, train and test queries and ground truth of a bundle as `.fvecs` / `.ivecs`.
- **B1 DARTH official code** (linked from https://mchatzakis.github.io/declarative-recall/). Build its Faiss fork; index with M = 16, efConstruction = 200; train its predictor on our train queries; run at recall targets 0.95 and 0.97 on our test queries; record recall (mean, and share below target), distance computations, time, and the same for its plain-HNSW baseline. Try the Mac first; if the build fights Apple Silicon for more than an hour, use a Linux cloud VM (8 vCPU, 32 GB).
- **B2 LAET.** First check whether DARTH's repository already contains LAET as a competitor (the paper compares against it); if so, use that. Otherwise try the original (https://github.com/efficient/faiss-learned-termination, 2018 Faiss) on Linux; if it takes more than half a day, port its search-loop change to current Faiss and say so in the report.
- B1 and B2 runner done Nov 15: the `baselines` step (`docs/BASELINES.md`, DECISIONS 48). The DARTH repository ships LAET, so B2 uses it. Run on msmarco1m and gist1m in quiet run 4.
- **B3** (Nov 16, DECISIONS 50): rows for DARTH+ (`darth-plus`, the README default) at the authors' settings, and DARTH, DARTH+ and LAET at efSearch 1024 (labelled "not the authors' setting"), so the authors' code has a bar at 0.97 to 0.99. Run on msmarco1m and gist1m in quiet run 6 (made at a00d639 and c4642b1, committed in c4642b1 and 5bcb2c5); DARTH at 1024 on gist1m was refused for memory (about 14.7 GiB against a 13 GiB budget), and on GIST1M the authors' code still has no bar above about 0.98 mean recall (`docs/EVAL.md`).
- **D1 Second dataset on the authors' home turf: GIST1M** (960-d; DARTH reports on it). Loader for `.fvecs`; train and test queries sampled from its learn set (20K / 5K, disjoint), since the official query set has only 1,000. Run our pipeline and B1 on it.
- These are build-and-run jobs with little project context: good for Claude Code on the Mac or the VM.

## Phase 4: making Budget Beam better

- **M0 Diagnose first (offline, an hour).** From traces: where does the gap to the oracle come from? Split queries into stopped too late / too early / right; plot predicted vs actual gain; feature importance. Pick M1-M3 by what this shows. Done Nov 15: `docs/DIAGNOSIS.md` (the `diagnose` step, half A only). It ranks M3's lower start (Vamana) and a horizon to the last checkpoint (0.98 to 0.99, GIST) above M1, M1 above M2, and finds M3's coarser part above 256 harmful on GIST.
- **M1 Oracle imitation (most promising).** For a price lambda the oracle stops at `argmax_t (recall_t - lambda * work_t)`. Train a classifier on "would the oracle continue past this checkpoint?", using each query's own future work (removes the population-average work estimate). Features: the 21 + `log10(lambda)`, trained over about 12 prices so one model serves every price, including load control. Policy: continue iff the raw score is at least 0; knob = lambda. One model call per checkpoint. Compare offline against Budget Beam and the oracle, then timed.
- **M2 Local-scale feature.** Precompute per node the mean distance to its graph neighbours; at a checkpoint use `d1 / scale(top-1 node)` and `dk / scale`. A cheap hardness signal the model lacks.
- **M3 Checkpoint grid.** Finer stages below 32 (where most queries stop), coarser above 256. Needs re-tracing.
- **M4 Lambda without ground truth.** Shadow sampling: re-run a small sample of live queries at ef = 1024 off the hot path, estimate live recall, and adjust lambda with a slow feedback loop to hold the recall target. Test with a query stream that shifts toward hard queries. Also covers the mid-term claim that shadow labels can replace exact labels (train once on shadow labels and compare).
- Dropped: cheap gate before the model (a model call is 0.15 us; nothing to save), jump mode, time pricing.

## Phase 5: what the mid-term promised and what is left

Status on Nov 17, 2026. Numbers live in the records, not here (see State above).

| Mid-term item | Status | Task |
| --- | --- | --- |
| Speedup at matched recall, 2 datasets, 2 graph types | Done: MS MARCO 1M and GIST1M, on HNSW, NSG and Vamana (`pareto`, quiet run 3) | - |
| Beat one-shot baseline | Our implementation: in the `pareto` and `vs_rule_*` records; the authors' LAET: below | - |
| Official DARTH / LAET code | Authors' DARTH and LAET done on msmarco1m and gist1m (quiet run 4; HNSW only, their code). DARTH+ (the README default) and efSearch 1024 rows for all three (B3): quiet run 6 on msmarco1m and gist1m; DARTH at 1024 refused for memory on gist1m, so above about 0.98 mean recall on GIST1M their code has no bar (`docs/EVAL.md`) | B3 done (Ada-ef only if time) |
| Flat latency under load, real server | Done | - |
| Load control | Done | - |
| Tail control within 1.5x of fixed p99 | Fails in the default configuration (p99 1.4x to 2.3x fixed ef's, `docs/EVAL.md`). Tuned row cap256 (V3, quiet run 5, `results/<exp>/tuned/pareto/`): within 1.5x at 0.97 on MS MARCO HNSW and NSG and at 0.99 on Vamana, not at 0.95 on HNSW and NSG or at 0.97 and 0.98 on Vamana, out of range at 0.98 and 0.99 on HNSW and NSG and above 0.92 on GIST1M; its rival one_shot_cap256 cuts v1's margin to 1.03x to 1.12x at 0.95 and 0.97 on MS MARCO (`docs/EVAL.md`) | V3 done; T1 done: `tuned_pairs` (Nov 16) and `tuned_caps` (rerun after T1c, caps from 24, Nov 17: one_shot chose 48, 64 and 128 at 0.90, 0.92 and 0.95 on msmarco1m and msmarco1m_nsg, where v1's counted margin over it is 1.04x to 1.11x). **T2**: `tuned_caps_timed --caps 48 64 128` on msmarco1m and msmarco1m_nsg (quiet; DECISIONS 57), not yet run |
| Shadow labels as good as exact labels | Not tested | M4 |
| Gain grows with corpus size | 200K (old kernel, a different sample and queries) and 1M only. E3 written (Nov 16): nested 250K / 500K subsets of the msmarco1m bundle with its queries (`scripts/subset_bundle.py`, `docs/DATA.md`), configs `msmarco250k`, `msmarco500k` = msmarco1m's with only the names changed; the 1M point is the committed msmarco1m record. `offline` and `pareto` ran in quiet run 6 (made at 5bcb2c5 and 95e3733, committed in 95e3733 and 45d2115): Budget Beam's time speedup over fixed ef (the fastest plain search) at 0.95 / 0.97 is 1.22x / 1.29x at 250K, 1.27x / 1.44x at 500K and 1.33x / 1.53x at 1M (quiet run 3, another night), over one_shot 1.12x / 1.11x, 1.17x / 1.17x and 1.21x / 1.16x (`pareto/vs_rule_*_seconds`) | E3 `offline pareto` done; `timed disk cost` optional; 2M only if the trend is worth extending |
| Ablations (horizons, grid, features, training size, recall floor) | Only model size, and V2a's variants (half A, `docs/V2.md`). E8 written (Nov 16): the `ablate` step (DECISIONS 53, `docs/ABLATIONS.md`): horizons, feature groups, training size, model size, coarse and fine grids, recall floors, seeds, each v1 with one change and read on half A in counted distances. Records from Nov 16 on all four experiments (made at f9adb72, 2a6847e, 6a234ee and 5e888ea, committed in 2a6847e, 6a234ee, 5fc9350 and f9adb72); v1 and one_shot equal the variants records. IMP-A (Nov 17, DECISIONS 58): bound rows bb_exact and bb_done, per-query price rows price_need_m50 and price_need_p50, and the depth records, written with `--ablate-rows` on all four experiments (made at 5883483, committed in 9ca99e3, a2eb210, 44ed6b4 and 19be78f) | E8 and IMP-A run; results section of `docs/ABLATIONS.md` done (W1, Nov 22: from the committed E8, IMP-A, IMP-B, IMP-C2 and R1 records) |
| Disk I/O | Modelled (G3 tier 1, `disk`, quiet run 3); no measured disk index | G3 tier 2 |
| Report, slides | W1 done (Nov 22): figures F1 to F11, tables T0 to T13 and slide figures from committed records only (`make figs`, `scripts/figs/`, `report/README.md`; F1 an illustration from cached traces); `report/CHECKS.md` has no mismatch | Writing the report and slides |

## Order and who does what

1. H1, H2, F1, F2 (execution)
2. G0, G1, then G2 (execution)
3. B0, B1, B2, D1 (execution, Claude Code)
4. M0, then M1 design review (planning), M1-M2 (execution)
5. E3, E8, M4, G3 as time allows; W1 from Nov 24

Rules for every task: keep `make test` green; add a test when behaviour changes; every number from a record in `results/`; timing runs on a quiet, plugged-in Mac.

## Machine limits (MacBook Pro, 16 GB RAM, 8 P-cores)

- Keep peak memory under about 10 GB. During an HNSW build the vectors exist twice (our array and hnswlib's copy); check that `GraphIndex` does not hold a third.
- MS MARCO (384-d, 1.5 GB per million vectors): E3 sweep is 250K / 500K / 1M / 2M. 2M fits (about 7 GB peak) but needs 1M more passages embedded with `scripts/embed_msmarco.py`; do it only if the 250K-1M trend is worth extending. 4M does not fit.
- GIST1M (960-d, 3.8 GB of vectors): about 8 GB peak at build. Fits with other apps closed; build once, cache, and free the hnswlib index before tracing.
- Vamana R = 64 at 1M: 256 MB of adjacency, no issue.
- Disk mode (G3 tier 2): the data fits in RAM, so reads must bypass the page cache (`F_NOCACHE`), otherwise the measurement means nothing.
