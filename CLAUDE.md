# Budget Beam: working notes for agents

Read `docs/SCOPE.md` (what we claim) and `docs/DESIGN.md` (how it is built) first.

## Commands
- `make build`: compile the C++ core into `python/budget_beam/_core*.so`
- `make test`: run the test suite (needs a build)
- `make smoke`: full pipeline on synthetic data
- `python -m budget_beam.cli <config.yaml> --steps offline timed pareto loaded model_size`
- `python -m budget_beam.ssd`: measure one uncached 4 KB SSD read (needed by the `disk` step)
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
- The fixed-ef baseline is tuned on a fine grid of list sizes (every integer ef near
  a target in pareto) and checked against the graph libraries' own searches
  (hnswlib and Faiss HNSW for HNSW, Faiss for NSG; none runs on macOS for Vamana),
  timed in the same passes. Do not weaken it.
- Pareto and disk brackets: a point within 0.3 recall points on each side of every
  target, or the step fails. Timing: 5 passes, rotated order, intervals over passes
  and queries.
- Train, half A and half B queries are disjoint by content (checked at bundle load).
- Every reported number comes from a JSON record under `results/`; records carry the
  resolved config, commit, dirty flag and chip.

## Tests that must keep passing
- expansion order is independent of list size
- a resumed search equals a fresh search at the same list size
- the live loop stops exactly where the offline replay says, for every policy
- the flattened forest equals the trained model's predictions
- list curves equal fresh searches at every list size, on every graph kind

## Conventions
- C++: Google style, headers in `cpp/include/bb`, one class per header, no file over ~250 lines.
- Python: type hints, small modules, docstrings say why, not what.
- Keep comments short and factual. No commented-out code.
- Timing claims need a quiet machine, `reps >= 3`, and the chip recorded (records do this).

## Known gaps
- `scripts/embed_msmarco.py` is written but has not been run.
- The GIST1M loader (`python -m budget_beam.data.gist`) and `scripts/export_fvecs.py`
  are tested on small synthetic files only; neither has run on the real GIST1M files.
- The `loaded` step has only been smoke-tested on a 2-core sandbox.
- Vamana (`graph: {kind: vamana}`, our port of the DiskANN builder) is tested on
  synthetic data only; it has not been run on MS MARCO 1M.
- The A2a protocol (dense ladders, rotated 5-pass timing, Faiss HNSW reference,
  recall-matched `loaded`, content check of the query split) is tested on synthetic
  data only; no record under `results/` was made with it yet.

## Evaluation
Every task follows docs/EVAL.md (true, not inflated results).
