# Budget Beam: working notes for agents

Read `docs/SCOPE.md` (what we claim) and `docs/DESIGN.md` (how it is built) first.

## Commands
- `make build`: compile the C++ core into `python/budget_beam/_core*.so`
- `build/compile_commands.json` (for clangd) is written by `make build`; it changes no
  compile or link flag (the core library builds byte-identical)
- `make test`: run the test suite (needs a build)
- `make smoke`: full pipeline on synthetic data
- `python -m budget_beam.cli <config.yaml> --steps offline timed pareto loaded model_size`
  (also `disk`, `cost`, `tail`, `jump`, `diagnose`: M0, and `variants`: V2a; the last two
  read half A only and time nothing; `tuned_pareto` and `tuned_disk`: V3, the labelled
  tuned rows grid10 and cap256 beside every default row, records in
  `results/<exp>/tuned/`)
- `python -m budget_beam.ssd`: measure one uncached 4 KB SSD read (needed by the `disk` step)
- `scripts/build_baselines.sh`: build the authors' DARTH and LAET at the pinned commits
  (`baselines/pins.env`) into `$BUDGET_BEAM_EXTERNAL` (default `$BUDGET_BEAM_DATA/external`);
  needed by the `baselines` step (B1, B2, B3, `docs/BASELINES.md`), which loads only the
  bundle; `--rows` picks its rows (darth, laet, darth_plus, darth_ef1024,
  darth_plus_ef1024, laet_ef1024; default all), `--memory-gb` its memory budget
- `python -m budget_beam.microbench <config.yaml>`: us per distance, single thread, for fixed
  ef, staged bookkeeping and the library references (a tuning guide: prints only, never
  writes to `results/`)
- Data and caches live in `$BUDGET_BEAM_DATA` (default `./data`), never in git.

## Invariants (change only with a `docs/DECISIONS.md` entry)
- One decision code path. Policies decide in C++ (`cpp/src/policy.cpp`). Python never
  re-implements a decision; it thresholds scores the C++ policy produced.
- One feature code path. `FeatureExtractor` is used for traces and for serving.
- Distances are squared L2. Text embeddings are unit length, so this equals `2 - 2 cos`.
- Recall is tie-aware recall@k against exact ground truth (`metrics.py`).
- Knobs are calibrated on half A of the test queries with the inner-margin procedure
  (`calibrate.py`) and reported on half B. Never tune on B. Two stated uses of B
  (DECISIONS 24, 29): pareto/disk place near-target ladder points by B's recall
  (sampling only, every policy alike), and `loaded` may lower Budget Beam's price
  (never raise it) to match fixed ef's recall on the served requests.
- The fixed-ef baseline is tuned on a fine grid of list sizes (in pareto and disk: the
  two integer list sizes on each side of every target, DECISIONS 40) and checked
  against the graph libraries' own searches (hnswlib and Faiss HNSW for HNSW, Faiss
  for NSG; none runs on macOS for Vamana), timed in the same passes. Do not weaken it.
- Pareto and disk read curves at 0.90, 0.92, 0.95, 0.97, 0.98, 0.99 (`curve_targets`);
  every other step uses `targets` (0.95, 0.97). Brackets: a point within 0.3 recall
  points on each side of every target, or the step fails; a target outside a policy's
  knob range (out of range) or between two candidate knobs already more than 0.3 apart
  (knob limit) is reported instead (DECISIONS 34). Timing: 5 passes,
  rotated order, intervals over passes and queries. Intervals never drop a
  bootstrap draw that misses the target and always hold their estimate; ladders
  reach 1 point past the end targets where the knobs allow (DECISIONS 45).
- Overhead (feature and policy time) comes from a separate instrumented pass
  (`cpp/src/probed_query.cpp`); never put clocks or counters in the timed loop.
- Train, half A and half B queries are disjoint by content (checked at bundle load).
- Every reported number comes from a JSON record under `results/`; records carry the
  resolved config, commit, dirty flag and chip.

## Tests that must keep passing
- expansion order is independent of list size
- a resumed search equals a fresh search at the same list size
- the live loop stops exactly where the offline replay says, for every policy
- the flattened forest equals the trained model's predictions
- list curves equal fresh searches at every list size, on every graph kind
- every interval in every record holds its estimate (`tests/test_intervals.py`,
  `estimates_outside` in the step tests)
- the instrumented pass stops where the timed pass does, with the same work and model
  calls, for every policy and graph kind
- distances and whole staged traces are bit-identical to the kernel that built the Nov 15
  caches (`tests/test_kernel.py`, NEON builds); a change that breaks this invalidates
  every graph, trace and model cache and needs a `docs/DECISIONS.md` entry

## Conventions
- C++: Google style, headers in `cpp/include/bb`, one class per header, no file over ~250 lines.
- Python: type hints, small modules, docstrings say why, not what.
- Keep comments short and factual. No commented-out code.
- Timing claims need a quiet machine, `reps >= 3`, and the chip recorded (records do this).

## Known gaps
- The committed records of the default configuration (`offline`, `timed`, `loaded`,
  `cost` on gist1m, msmarco1m, msmarco1m_nsg and msmarco1m_vamana) were made at
  `cedd3e7` (K1, with A2a, A2b and R1) and committed in `047b8d3` (quiet run 2, Nov 15);
  `pareto` and `disk` at `282d174`, after F1 (DECISIONS 45), committed in `9a4cc28`
  (quiet run 3); `diagnose` at `35276e4`. `model_size`, `tail` and `jump` were not
  rerun after K1: their only records (`results/msmarco1m_cap256_oldkernel/`,
  `results/msmarco200k/`) come from older kernels and configurations.
- `scripts/embed_msmarco.py` is written but has not been run.
- GIST1M was re-imported on Nov 15 with repeated learn vectors dropped (DECISIONS 43;
  `gist1m.json` in the data directory); the import matched the official ground truth
  on 100 queries and the bundle passes the content check. Reading an `.fvecs` export
  back against its bundle is tested on synthetic data only.
- Vamana (our port of the DiskANN builder) is not checked against the authors' code.
- The V2a variants (`variants` step, DECISIONS 47, `docs/V2.md`) are measured offline
  on half A only; none has been timed or read on half B.
- The `baselines` step (official DARTH and LAET, DECISIONS 48) has records for
  msmarco1m (made at `51db7b8`, committed in `cc2dffc`) and gist1m (made at `cc2dffc`,
  committed in `5bc4ecb`), quiet run 4; their code searches HNSW only, so not NSG or
  Vamana.
- The V3 tuned steps (`tuned_pareto`, `tuned_disk`, DECISIONS 49) have no records yet.
- The B3 rows of the `baselines` step (DARTH+, and efSearch 1024 rows labelled "not the
  authors' setting", DECISIONS 50) have no records on real data yet.

## Evaluation
Every task follows docs/EVAL.md (true, not inflated results).
