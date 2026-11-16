# The authors' DARTH and LAET (tasks B1, B2)

The `baselines` step runs DARTH and LAET from the authors' own code on our data,
and compares each method only with the plain HNSW search of the same codebase, at
exactly equal recall. Milliseconds are never compared across codebases: what
leaves the step are ratios within their codebase and distance counts.

Status (Nov 15): runner done and checked on a 10,000-vector synthetic smoke
(`configs/smoke_baselines.yaml`, not a result). Not yet run on gist1m or msmarco1m,
so this file holds no numbers.

## Source

| What | Where | Pinned |
| --- | --- | --- |
| DARTH (SIGMOD 2026), its Faiss fork, LAET, the plain HNSW baseline | https://github.com/MChatzakis/DARTH (linked from the authors' page, https://mchatzakis.github.io/declarative-recall/) | `87e84a9817e099b8cbd4292dab9cdadcbbba9c35` (Nov 13, 2026) |
| LightGBM (DARTH links its C API) | https://github.com/microsoft/LightGBM | tag v4.6.0, `d02a01ac6f51d36c9e62388243bcb75c3b1b1774` |

Pins live in `baselines/pins.env`. `scripts/build_baselines.sh` clones both into
`$BUDGET_BEAM_EXTERNAL` (default `$BUDGET_BEAM_DATA/external`, never in git), refuses
a checkout that is not exactly the pin or has local changes, and builds with the
DARTH README's flags (Release, no GPU, no Python). On macOS it adds Homebrew
libomp's include and library paths: Apple clang has no OpenMP, and the DARTH
executables include `omp.h` directly, which GCC finds without a path. No source
file of theirs is changed. `manifest.json` records URLs, commits, compiler and
flags, and a hash of our driver; the step refuses a build whose pins or driver
differ from the repository, and every record carries `source`.

B2: the DARTH repository ships LAET (`competitors/laet`, the DARTH authors' port
of LAET into their Faiss fork, with its own pipeline), so that is what runs, as
docs/PLAN.md asks. The LAET authors' original code (2018 Faiss,
https://github.com/efficient/faiss-learned-termination) is not run.

## What runs where

1. Export (`data/export.py`, also `scripts/export_fvecs.py NAME --halves`): base,
   our 20,000 training queries, half A (all of it) and half B (the reported
   queries, up to `timing.max_queries`, the same queries as `pareto`), with our
   exact top-k ids. Digests are kept; a different export into the same folder is
   refused.
2. Their loader maps dataset names to fixed file names, so our files are linked
   under the `GIST1M` names (both datasets use that slot; the name only picks
   paths): training = ours, validation = half A, test = half B.
3. Their pipelines, unmodified: `darth_pipeline --method darth` and
   `laet_pipeline`. The first builds their HNSW (Faiss `IndexHNSWFlat`, M 16,
   efConstruction 200), cached and shared by both. Each trains on our training
   queries, uses half A as its validation split, searches half B at
   0.90, 0.92, 0.95, 0.97, 0.98, 0.99 and saves the ids it returns and its model.
4. Our driver (`baselines/driver/`, about 250 lines, built against their Faiss
   fork, not our core) loads their index and saved models and calls their own
   search functions (`search_DARTH`, `search_LAET`, `search_baseline`, and the
   fork's stock `IndexHNSW::search`), single thread: one untimed counting pass
   (a wrapper between the HNSW index and its storage counts every distance per
   query), then 5 timed passes, runs visited in our rotated order, 50 warm-up
   queries before each run. The step refuses to continue unless the driver's
   ids equal the pipeline's for every run, and their printed recall equals ours
   under their definition.
5. Recall is ours: `metrics.tie_aware_recall` on the distances of the returned
   ids, recomputed from our vectors, against our exact k-th distance. Their
   definition (share of our exact top-k ids returned) is kept beside it.
6. Their plain HNSW is sampled at integer efSearch values (`official/ladder.py`):
   for every official run's recall on half B and every target, two adjacent
   efSearch values that bracket it, found by bisection from our fixed-ef grid,
   plus one more on each side and points 1 recall point past the end levels.
   It is read at exactly the official method's recall by pareto's rule (log cost,
   linear in recall), with the 0.3-point bracket check: a wider bracket fails the
   step unless the two points are adjacent integers (knob limit), and a level no
   efSearch from k to 1024 reaches is printed "plain out of range".
7. Records under `results/<exp>/baselines/`: `<method>_<target>` (the method, its
   plain HNSW at equal recall, the ratios, and our `recall_target`, `one_shot` and
   `fixed` distances at exactly the target from the committed pareto records),
   `plain_hnsw_<target>` (their plain HNSW at exactly the target) and `setup`
   (sources, settings, index, the pipelines' printed training and tuning lines,
   every efSearch evaluated with its recall).

Intervals: distance ratios resample half-B queries; the plain cost is re-read at
the method's recall in every draw. Their searches are timed per whole pass (one
call over all queries, as their pipelines do; a call per query would allocate
Faiss's visited table each time), so time intervals resample passes and
queries' recalls, like our Faiss reference rows. Both plain searches run in the
same passes; the time speedup is against the faster one at that recall, and
both ratios are kept.

## Settings and their source

All are passed explicitly, recorded in every record (`settings`), and are the
authors' defaults except where the task fixes them.

| Setting | DARTH | LAET | Source |
| --- | --- | --- | --- |
| HNSW M, efConstruction | 16, 200 | same index | task B1 (our HNSW); their scripts use 32, 500 |
| efSearch (search budget) | 500 | 500 | `experiments/run_darth.sh`, `run_native_competitor.sh`; pipeline defaults |
| Method | `darth` | `laet` | `run_darth.sh` default; `darth-plus` (README default) is DARTH+ |
| Trees, leaves, learning rate, min leaf size, seed | 100, 31, 0.1, 20, 42 | same | pipeline defaults (LightGBM `regression`) |
| Training trace | a row every 10 base-layer distances | one row at exactly 100 distances | pipeline defaults (`logging-interval`, `fixed-amount-of-search`) |
| Prediction intervals | ipi = mean distances to reach the target / 2, mpi = / 10, from training queries | n/a | pipeline defaults (`ipi-divisor`, `mpi-divisor`) |
| Knob | declared target = the target, not tuned | multiplier, binary search on half A for mean recall >= target | the authors' own procedure |
| Queries | train 20,000 (theirs: 10,000), validation = half A, test = half B | same | task |
| k | 10 | 10 | ours |
| Threads | all cores for build, traces and training; 1 for every reported search | same | task; `darth_threading.sh` also times on one thread |

## Differences from our re-implementations

Ours: `recall_target` (DARTH-style) and `one_shot` (LAET-style), `policies.py`,
`model/train.py`, `cpp/src/policy.cpp`.

### DARTH

| | Authors' DARTH | Our `recall_target` |
| --- | --- | --- |
| Features | 11: step, distances, insertions, first base-layer distance, and the nearest, farthest, mean, variance, 25th, 50th and 75th percentile of the current top-k distances | 21 (`features.h`): list size, distances, expansions, d1, dk and ratios, drops since the last checkpoint, top-k overlap and stability, first-distance statistics, frontier density, distances since the top-k changed, and others |
| Model | LightGBM, 100 trees x 31 leaves, lr 0.1, min leaf 20, through LightGBM's single-row C API | 30 trees x 15 leaves, lr 0.15, min leaf 50, flattened and evaluated by our C++ forest (LightGBM if installed, else scikit-learn; this machine's `.venv` has no LightGBM) |
| Label | recall without ties (share of exact top-k ids) | tie-aware recall |
| Training rows | every 10 base-layer distances of a plain efSearch 500 search, 20,000 queries | every checkpoint (19 list sizes, 16 to 1024) of the same 20,000 queries |
| When it predicts | every `interval` base-layer distances, interval = mpi + (ipi - mpi) x max(0, target - predicted), once k results exist | at the end of each of the 19 stages |
| Stop | predicted recall >= declared target | predicted recall >= knob |
| Knob | the declared target, as the authors run it | calibrated on half A (inner margin), like every rule of ours |
| Search budget | stops at efSearch 500 at the latest | up to L = 1024 |

### LAET

| | Authors' LAET (DARTH repository's port) | Our `one_shot` |
| --- | --- | --- |
| Features | 5 + d: first base-layer distance, nearest and 10th distance, their ratios to the first, and the whole query vector (384 or 960 values) | the 21 features at the first checkpoint, no query vector |
| Model | LightGBM, 100 x 31, lr 0.1 | 30 x 15, lr 0.15, our C++ forest |
| Label | base-layer distances at which a plain efSearch 500 search first reaches its best recall (sampled every 10 distances) | log2 of the first grid list size with perfect recall (2048 if none) |
| When it predicts | once, at exactly 100 base-layer distances | once, after the first stage (L = 16) |
| After the prediction | continues the same search until distances >= multiplier x prediction, or the efSearch 500 search ends | one plain stage to the predicted list size, any integer 16 to 1024 |
| Knob | multiplier 0.10 to 5.00 in steps of 0.05, binary search on half A, first that reaches the target (no margin) | log2 offset, inner-margin calibration on half A |

### Both

| | Authors' code | Ours |
| --- | --- | --- |
| Graph | Faiss `IndexHNSWFlat` (M 16, efC 200), built multi-threaded by their fork: their own graph | hnswlib HNSW, same M and efC: another graph |
| Search loop | Faiss HNSW: candidate heap bounded by efSearch, result heap of k, stops when efSearch candidates are closer than the next | our kernel (hnswlib layout: result heap of L, candidate heap, a pile for resuming) |
| Distance kernel | Faiss `fvec_L2sqr` and `distances_batch_4` as built for arm64 (`FAISS_OPT_LEVEL` generic) | our NEON squared L2 (`distance.h`) |
| Distance ties in the search | heap order | broken by node id (the order property) |
| Distances counted | ours: every distance, upper layers included (their own counter, base layer only, is kept as `dist_layer0_mean`) | every distance, upper layers included (the node the descent ends at is scored once more) |
| Expansions | not counted (their code has no counter) | counted |
| Timing | per whole pass over half B | per query |
| Training, calibration, reporting queries | the same 20,000 / half A / half B, by content | same |

## What could not be matched

- One graph for all: their methods run on their Faiss graph, ours on our hnswlib
  graph. This is why every comparison is within one codebase, and distances
  across codebases come with each side's own plain HNSW beside them
  (`plain_hnsw_<target>` against our `fixed`).
- Per-query latency: their searches run as one batch call, so there is no p99
  for them and time intervals vary only with passes and recalls.
- Expansions (and so SSD reads) for their methods: no counter without changing
  their code.
- A search past efSearch 500 (their recommended budget): at targets near the top
  of the curve (0.99 on GIST1M) DARTH and LAET reach only what efSearch 500 reaches;
  the record shows the recall they got, and LAET prints the targets its
  multiplier search cannot reach on half A (out of range).
- DARTH's declared target is a per-query target, not tuned to a mean; its mean
  recall on half B lands where it lands (`meets_target`), and the equal-recall
  ratio is read at that recall.
- Our tie-aware labels: their models train on recall without ties, as they ship.
- DARTH+ (the README's current default method) is not run; B1 is DARTH.

## Where we are weaker

- Nothing has run on real data yet; the smoke shows the pipeline works and that
  recall agrees with our ground truth (driver ids equal the pipelines' ids; their
  printed recall equals ours under their definition; a fresh brute-force search
  gives the same recall), nothing about speed.
- The DARTH repository's LAET is a port by the DARTH authors, not the LAET
  authors' code.
- Memory on GIST1M is not measured. Their DARTH pipeline holds the vectors, its
  index (another copy) and every training row (a row every 10 distances of an
  efSearch 500 search for 20,000 queries) at once; on a 16 GB Mac this may not
  fit. The authors' default is 10,000 training queries; the task fixes 20,000.
- Timing is per pass; with 5 passes the time interval is coarse.
- MS MARCO runs under the GIST1M slot of their loader (paths only).
