# The authors' DARTH, DARTH+ and LAET (tasks B1, B2, B3)

The `baselines` step runs DARTH and LAET from the authors' own code on our data,
and compares each method only with the plain HNSW search of the same codebase, at
exactly equal recall. Milliseconds are never compared across codebases: what
leaves the step are ratios within their codebase and distance counts.

Status (Nov 16): DARTH and LAET at the authors' efSearch 500 (B1, B2) ran on
msmarco1m and gist1m in quiet run 4 (`results/<exp>/baselines/`; the numbers are in
`docs/EVAL.md`, "Where we are weaker"). The B3 rows (DARTH+, and all three methods
at efSearch 1024, below) are written and checked on the 10,000-vector synthetic
smoke (`configs/smoke_baselines.yaml`, not a result) only; they have no records on
real data yet.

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
3. Their pipelines, unmodified: `darth_pipeline --method darth` (or
   `--method darth-plus`) and `laet_pipeline`, one run per row (below). The first
   builds their HNSW (Faiss `IndexHNSWFlat`, M 16, efConstruction 200), cached and
   shared by all rows. Each trains on our training
   queries, uses half A as its validation split, searches half B at
   0.90, 0.92, 0.95, 0.97, 0.98, 0.99 and saves the ids it returns and its model.
4. Our driver (`baselines/driver/`, about 400 lines in three files, built against their Faiss
   fork, not our core) loads their index and saved models and calls their own
   search functions (`search_DARTH`, `search_DARTH_plus`, `search_LAET`,
   `search_baseline`, and the fork's stock `IndexHNSW::search`), single thread: one untimed counting pass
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
7. Records under `results/<exp>/baselines/`: `<row>_<target>` (the method, its
   plain HNSW at equal recall, the ratios, and our `recall_target`, `one_shot` and
   `fixed` distances at exactly the target from the committed pareto records),
   `plain_hnsw_<target>` (their plain HNSW at exactly the target) and `setup`
   (sources, settings, index, the pipelines' printed training and tuning lines,
   every efSearch evaluated with its recall), and `setup_<row>` (that row's
   pipeline, memory estimate and measured peak, and the ladder it was timed with).

Intervals: distance ratios resample half-B queries; the plain cost is re-read at
the method's recall in every draw. Their searches are timed per whole pass (one
call over all queries, as their pipelines do; a call per query would allocate
Faiss's visited table each time), so time intervals resample passes and
queries' recalls, like our Faiss reference rows. Both plain searches run in the
same passes; the time speedup is against the faster one at that recall, and
both ratios are kept.

## Rows (task B3)

At efSearch 500 their methods stop where a plain efSearch 500 search stops: near
0.96 mean recall on GIST1M, so the authors' code had no bar at 0.97 to 0.99. A row
is one method at one search budget, with its own records (`<row>_<target>`,
`setup_<row>`), work folder and pipeline cache:

| Row | Method | efSearch | Setting |
| --- | --- | --- | --- |
| `darth` | `darth` | 500 | the authors' (B1) |
| `laet` | `laet` | 500 | the authors' (B2) |
| `darth_plus` | `darth-plus` | 500 | the authors' (B3) |
| `darth_ef1024` | `darth` | 1024 | not the authors' setting (B3) |
| `darth_plus_ef1024` | `darth-plus` | 1024 | not the authors' setting (B3) |
| `laet_ef1024` | `laet` | 1024 | not the authors' setting (B3) |

efSearch 1024 is the largest list size of our grids and the end of their plain
HNSW ladder; every record of those rows carries `setting` = "not the authors'
setting (efSearch 1024; the authors use 500)" and the tables print it. The
pipeline's efSearch sets both the search budget and the depth of its training
traces, so at 1024 the models are trained on deeper traces too; everything else
is the authors' default. Queries whose prediction never reaches the target run to
the end of the efSearch search: on the smoke, DARTH+ returned the same ids at 500
and 1024 with the same model, and 37 of 500 queries did about 1.5 times the
distances at 1024 (not a result).

`--rows` picks rows (default: all six); each run times its rows with a freshly
placed plain HNSW ladder in the same passes, and the table is printed from every
record on disk, so running one row leaves the others' records, and the table
rows, as they are. `plain_hnsw_<target>` and `setup` are written only by a run
that includes both `darth` and `laet`. The arguments of the B1/B2 pipelines are
unchanged (a test checks it), so their caches are reused, not rerun.

**DARTH+** (`--method darth-plus`; DARTH+ preprint, https://hal.science/hal-05566027,
same repository and pin). What it changes against DARTH, from the pinned code
(`darth-runners/darth_pipeline.cpp`, `faiss/impl/DeclarativeRecall.h`,
`faiss/impl/HNSW.cpp`):

- Training traces: a row every 20, 10 or 5 base-layer distances while the trace's
  recall is below 0.5, below 0.7, or above (`--logging-intervals 20,10,5`), and the
  trace stops 30% past the distances at which its recall first reaches 1
  (`--cutoff 30`). DARTH keeps a row every 10 distances to the end of the search.
- Features: DARTH's 11 plus 8 statistics of the query vector (mean, standard
  deviation, minimum, maximum, median, L1 and L2 norm, range), 19 in all. Their
  pipeline computes the 8 for all queries before its search clock starts; a served
  query has to compute them, so our driver computes them inside every timed pass
  and reports their share of the pass (`query_features_share`, measured in a
  separate untimed call).
- The stop: the same interval rule as DARTH (next check after mpi + (ipi - mpi) x
  max(0, target - prediction) distances, ipi and mpi from the training queries with
  the same divisors), and it stops when the prediction, clipped to [0, 1], reaches
  the declared target. Without `--coverage` the conformal offsets are 0, so the
  predictor is the plain regression model (`CLASSIC_REGRESSION`).
- Not run: `darth-plus-lb` (quantile lower bound) and `--coverage` (conformal
  calibration on a separate split); the README's example uses neither.

**Memory** (`official/memory.py`). The DARTH pipeline holds the base vectors, its
index (another copy) and every training row at once. Before a pipeline starts,
two probes (the row's own pipeline and settings on its first 500 and 1,000
training queries, 100 validation and test queries) measure their peak resident
memory; the difference is the memory per training query, and the estimate is the
larger probe's peak plus that much per remaining training query (and validation
query, for DARTH and DARTH+). A row whose estimate is above the budget (physical
memory minus 3 GiB; `--memory-gb` sets another) is not started: every target gets
a record with `ran` false and the reason (`refused`, with the GiB it needs), and
`setup_<row>` keeps the probes. Every pipeline that runs records its measured peak
(`pipeline_peak_rss_bytes`). On the smoke the estimates were within -3% to +11% of
the measured peaks of the four B3 rows (101 to 408 MiB). A pipeline that fails for
another reason is recorded as refused with its message.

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

DARTH+ (`darth_plus`; `experiments/run_darth_plus.sh` is `run_darth.sh` with
METHOD=darth-plus, so efSearch and the model settings come from the same places):

| Setting | DARTH+ | Source |
| --- | --- | --- |
| Method | `darth-plus` | README example and `darth_pipeline` default; `run_darth_plus.sh` |
| efSearch | 500 (1024 in `darth_plus_ef1024`, not the authors' setting) | `run_darth.sh` EF_SEARCH; pipeline default |
| Trees, leaves, learning rate, min leaf size, seed | 100, 31, 0.1, 20, 42 | pipeline defaults (LightGBM `regression`) |
| Training trace | a row every 20 / 10 / 5 distances below recall 0.5 / below 0.7 / above; stops 30% past the distances at which recall first reaches 1 | pipeline defaults (`logging-intervals`, `cutoff`) |
| Prediction intervals | ipi = mean distances to reach the target / 2, mpi = / 10, from training queries | pipeline defaults for HNSW |
| Knob | declared target = the target, not tuned | the authors' procedure |
| Conformal calibration, lower bound | off (no `--coverage`, not `darth-plus-lb`) | README example |

The efSearch 1024 rows change only efSearch (and so the depth of the training
traces); `settings.efSearch` in their records says "not the authors' setting".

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
  of the curve (0.99 on GIST1M) DARTH, DARTH+ and LAET at the authors' setting reach
  only what efSearch 500 reaches; the record shows the recall they got, and LAET
  prints the targets its multiplier search cannot reach on half A (out of range).
  The `_ef1024` rows search further, at a setting the authors do not use, and are
  labelled so.
- DARTH's declared target is a per-query target, not tuned to a mean; its mean
  recall on half B lands where it lands (`meets_target`), and the equal-recall
  ratio is read at that recall.
- Our tie-aware labels: their models train on recall without ties, as they ship.
- DARTH+'s query-vector features are timed with the search (their pipeline leaves
  them out of its clock); the share is in every DARTH+ record.

## k other than 10 (task K, DECISIONS 54)

The step runs at k = 10 only: the CLI and `run_baselines` refuse any other k
before anything is opened or exported. k is passed end to end (the pipelines'
`--k`, the driver's `--k`, our recall against the bundle's k-th distance and its
top-k ids, which are the config's k once the workspace swaps them in), but a run
at k = 100 would still need:

- an export folder per k: `<bundle>_fvecs/export.json` pins the digests of the
  k = 10 ground-truth arrays, so a 100-column export into the same folder is
  refused as a clash (base and queries would be written again, or linked);
- the authors' HNSW index shared with the k = 10 run (`graph_from` for this step):
  it is cached under the experiment's own name, so a k experiment would build a
  second index, and their comparison would not be on the same graph;
- a smoke run of every row at k = 100 against the pinned build: their loader
  takes ground truth with at least k columns and their recall is the share of the
  exact top-k ids (multiples of 0.01 at k = 100), which is untested here; the
  memory probes were checked at k = 10 only;
- at k = 1, DARTH rounds its predicted recall to 0 or 1 at 0.5
  (`faiss/impl/DeclarativeRecall.cpp`), so its declared target enters only the
  prediction interval.

Why DARTH's interval settings are the same from declared 0.92 to 0.99 at k = 10
(`results/*/baselines/table.txt`: ipi 448, mpi 90 on msmarco1m from 0.92 up): its
per-query recall is the share of the exact top-k ids returned,
`matches / k` (`DeclarativeRecallDataManager::get_recallk`), so at k = 10 every
training label is one of 0, 0.1, ..., 1. The intervals come from the mean
distances at which a training query's label first reaches the target
(`darth_pipeline.cpp`, `intervals`: `y >= target`), and for every target above
0.9 that is the first row with label 1, so ipi and mpi are identical there. The
declared target itself is not rounded: the search compares it with the
regressor's continuous prediction (`interval = mpi + (ipi - mpi) x
max(0, target - predicted)`), so stops still differ between targets.

## Budget Beam on the authors' graph (task G, DECISIONS 60)

Everything above compares each side with its own plain search on its own graph:
their methods on their Faiss graph, ours on our hnswlib graph. `gist1m_faissgraph`
removes the graph difference. It searches the authors' own `IndexHNSWFlat` of GIST1M
(the index above, M 16, efConstruction 200, built by their fork; 1M nodes on 6 levels,
entry 118295) with our kernel. The graph is imported read-only with all its levels
(`graph_import`, never built or written). Traces, models and records are kept under
the new name. Everything else is the default configuration. Nothing is timed: the
`counted` step reads every policy at pareto's ladder on half B, from the offline
replay, at exactly each target. Records are in `results/gist1m_faissgraph/counted/`
and labelled "counted, imported graph", made at `11a7036` and committed in `f4608b3`.

**Check: our plain search against theirs on the same graph** (`import_check`). This
covers the first 500 half-B queries at every efSearch of the committed `plain_hnsw`
brackets (180 to 891) and at 500 and 1024. Their side is the driver's saved runs,
which reproduce the committed recall at every efSearch the committed ladder holds. The
tolerance, fixed before the run, was the same top-10 ids on at least 99% of queries
and distances within 1%.
- Ids: the same top-10 set on 99.8% to 100% of queries (mean overlap at least 0.9998).
- Distances: ours / theirs is 1.0001 to 1.0003. Per query, ours is theirs plus 1 on
  98.6% to 99.4% of queries: our kernel scores the node the descent ends at once more.
  The rest differ by -12 to +65 distances, from ties or the last bit of the two
  distance kernels.
- At exactly 0.90 to 0.98 on all of half B, our fixed ef needs 1.0001x to 1.0003x the
  distances of the committed `plain_hnsw_<target>`. At 0.99 neither reaches the target.

Both tolerances hold, so their plain HNSW and our fixed ef are the same baseline on
this graph.

**Budget Beam's saving over plain search, by graph** (distances at exactly the
target, fixed ef / Budget Beam; their graph: `counted`, intervals over half-B
queries; our graph: the committed gist1m pareto records, quiet run 3, `282d174`, a
different graph and different traces, not paired):

| Target | Their graph | Our graph | Over one_shot, their graph | Over the best other rule, their graph |
| --- | --- | --- | --- | --- |
| 0.90 | 1.10x [1.08, 1.12] | 1.10x [1.08, 1.12] | 1.16x [1.14, 1.19] | one_shot 1.16x [1.14, 1.19] |
| 0.92 | 1.10x [1.08, 1.12] | 1.12x [1.10, 1.14] | 1.14x [1.12, 1.17] | one_shot_staged 1.14x [1.12, 1.17] |
| 0.95 | 1.14x [1.11, 1.17] | 1.15x [1.13, 1.19] | 1.13x [1.10, 1.16] | one_shot_staged 1.12x [1.10, 1.15] |
| 0.97 | 1.21x [1.16, 1.24] | 1.20x [1.16, 1.24] | 1.10x [1.06, 1.13] | recall_target 1.09x [1.05, 1.11] |
| 0.98 | 1.12x [1.04, 1.16] | 1.14x [no interval] | tie 1.01x [0.97, 1.04] | tie, recall_target 1.00x [0.97, 1.03] |
| 0.99 | out of range | out of range | | |

The saving survives on their graph: at every target it is within 0.02 of the saving
on our graph. In expansions it is 1.15x to 1.31x.

**The authors' methods on their graph, against our rules at the same recall**
(`authors_<row>_<target>`). For each committed `baselines` record, fixed ef,
one_shot and Budget Beam are read at exactly that method's mean recall, on the same
graph and queries. The ratio is the method's distances / ours, paired over the
queries; above 1 means ours needs fewer. Our fixed ef there is 0.997x to 1.013x their
own plain HNSW at the same recall.
- Budget Beam needs fewer distances than every method at every recall it reaches:
  - DARTH 1.06x to 1.12x;
  - DARTH+ (efSearch 500) 1.08x to 1.16x;
  - LAET 1.10x to 1.14x (0.90 to 0.95);
  - LAET at efSearch 1024 1.13x to 1.20x;
  - DARTH+ at efSearch 1024 1.18x [1.15, 1.22] at recall 0.953.
- The exception is DARTH+ at efSearch 1024 at recall 0.977 (declared target 0.92),
  where Budget Beam is a tie (1.03x [0.99, 1.07]). The tie seen in quiet run 6 across
  graphs therefore holds on one graph too. There one_shot ties it (1.01x [0.98, 1.03]),
  and our fixed ef needs 0.89x its distances.
- At declared targets 0.95 to 0.99, DARTH+ at efSearch 1024 reaches 0.9829. That is
  above the end of every curve of ours on this graph (L = 1024), so it has no
  comparison there.
- DARTH at efSearch 1024 has no record: it was refused for memory.
- LAET at 0.97 and above has no record (efSearch 500), and at 0.98 and above none at
  1024: no multiplier reached the target on half A.

## Where we are weaker

- The B3 rows (DARTH+, efSearch 1024) have run on the smoke only, which shows the
  pipelines work and that the driver reproduces them (driver ids equal the
  pipelines' ids at every target; their printed recall equals ours under their
  definition), nothing about speed or recall on real data.
- The DARTH repository's LAET is a port by the DARTH authors, not the LAET
  authors' code.
- Memory: DARTH at efSearch 500 on GIST1M made 15.4 million training rows and ran
  (quiet run 4, peak not measured then). At efSearch 1024 or with DARTH+'s finer
  sampling a row may not fit on a 16 GB Mac; such a row is refused with its
  estimate, so the authors' code may have no bar at 0.97 to 0.99 on GIST1M. The
  estimate is linear in the training queries from two probes and was checked only
  on the smoke (-3% to +11%). The authors' default is 10,000 training queries; the
  task fixes 20,000, which a refused row could use to fit but does not.
- The efSearch 1024 rows are not the authors' setting: their training traces, and
  so their models, are deeper than the authors', which may help or hurt them.
- Timing is per pass; with 5 passes the time interval is coarse.
- MS MARCO runs under the GIST1M slot of their loader (paths only).
- Task G is counted only, on GIST1M only, and on one graph of theirs (M 16,
  efConstruction 200; their scripts use 32 and 500). Time on their graph is not
  measured, and time margins have been below distance margins in every timed run.
  MS MARCO's authors' index was not imported.
- On their graph Budget Beam's models are trained on traces of that graph, with the
  frozen defaults. The `authors_*` reading compares a method's one point with our
  curves read at its recall, so the bracket of our curve around that recall applies.
  Their counts come from their counter, and they match ours within 0.03% on plain
  search.
