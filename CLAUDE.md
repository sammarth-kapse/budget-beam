# Budget Beam: working notes for agents

Read `docs/SCOPE.md` (what we claim) and `docs/DESIGN.md` (how it is built) first.

## Commands
- `make build`: compile the C++ core into `python/budget_beam/_core*.so`
- `make test`: run the test suite (needs a build)
- `make smoke`: full pipeline on synthetic data
- `python -m budget_beam.cli <config.yaml> --steps offline timed pareto loaded model_size`
  (also `disk`, `cost`, `tail`, `jump`, and `diagnose`: M0, half A only, nothing timed)
- `python -m budget_beam.ssd`: measure one uncached 4 KB SSD read (needed by the `disk` step)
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
- K1 (faster kernel, DECISIONS 44) changes no distance or count, so `offline` records and
  all caches stay valid, but every timed number (`timed`, `pareto`, `disk`, `loaded`,
  `model_size`, `tail`, `jump`, `cost`) predates it; no record was made with it yet.
- `scripts/embed_msmarco.py` is written but has not been run.
- The GIST1M loader and `scripts/export_fvecs.py` have run once on the real GIST1M
  files (Nov 14; the import matched the official ground truth on 100 queries). No test
  reads the exported `.fvecs` back against the bundle. The loader now drops repeated
  learn vectors (DECISIONS 43); the Nov 14 bundle predates that, fails the content
  check, and must be re-imported, which redraws the queries (every gist1m cache and
  record is then stale).
- The `loaded` step has run on the Mac (7 workers) for gist1m and the old msmarco1m
  records, on a machine that was not quiet; its recall-matched form (A2a) has not run
  on real data.
- Vamana (our port of the DiskANN builder) has run on MS MARCO 1M (offline, timed,
  pareto, disk, before A2a); the port is not checked against the authors' code.
- The A2a protocol (dense ladders, rotated 5-pass timing, Faiss HNSW reference,
  recall-matched `loaded`, content check of the query split) and the A2b views (six
  curve targets, Budget Beam vs the best other rule, equal tail, oracle shares per
  unit, instrumented overhead pass, `cost` step) are tested on synthetic data only;
  no record under `results/` was made with them yet.
- R1 (two ladder points per side for fixed ef and one_shot, price 0 at the end of
  Budget Beam's ladder, the plan and time estimate, disk reusing pareto's timings) is
  tested on synthetic data only.
- F1 (DECISIONS 45): the committed pareto and disk intervals at the end targets are
  biased (draws that missed the target were dropped); no record was made with the fix
  or with the ladder points past the end targets yet.

## Evaluation
Every task follows docs/EVAL.md (true, not inflated results).
