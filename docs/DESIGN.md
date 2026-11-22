# Design

## The property everything rests on

Best-first graph search always expands the closest scored node that has not
been expanded. If such a node sits in the top `L`, it is also the closest
unexpanded node overall. "Closest" is a strict order: equal distances are
broken by node id in every comparison, since float distances do tie and an
arbitrary tie-break at the list boundary breaks the property. So a search with list size `L` makes exactly the first
moves of a search with any larger list size; `L` only decides where it stops.
`tests/test_search.py` checks this on every build.

Consequences:

- A search can be **resumed**: stop where `ef = 16` would stop, look around,
  then continue to where `ef = 20` would stop, and so on.
- Fixed `ef`, one-shot, recall-target, patience and Budget Beam are all
  **stopping rules on one trajectory**. One trace per query scores them all.

## Search kernel (`cpp/src/searcher.cpp`)

- **Results**: a max-heap of the `L` closest scored nodes, and **candidates**: a
  min-heap of nodes waiting to be expanded (the layout hnswlib uses). A stage
  ends when the closest candidate is farther than the worst result.
- **Pile** (`cpp/include/bb/pile.h`): scored nodes that fell out of the
  results, so no distance is ever computed twice. Entries added during a stage
  are made into one min-heap at the next checkpoint; widening pops the closest
  entries across those heaps, and the `frontier_close` feature counts pile
  entries within its band by walking each heap from the top. A checkpoint
  therefore costs about the entries added since the previous one plus those
  it takes or counts. Before K1 (Nov 15) widening ran `nth_element` over the
  whole pile and the feature scanned all of it, so every checkpoint cost about
  everything scored so far (`docs/AUDIT.md` section T).
- A small sorted array of the top `k` is kept on the side, so a checkpoint
  never has to sort the heap.
- The first kernel used a sorted array instead of heaps. Inserts shifted
  kilobytes of memory at large list sizes, which made deep searches far more
  expensive per distance than shallow ones (seen on MS MARCO 1M).
- Fixed-`ef` runs skip the pile entirely, so the baseline pays for nothing it
  does not use. The reference rows (hnswlib, Faiss) check its speed every run.
- **Memory** (K1). A search is limited by fetching vectors, not by arithmetic.
  An expansion first marks and collects its neighbours not scored yet, then
  scores them in row order while prefetching whole vectors three neighbours
  ahead; the HNSW descent does the same, and the adjacency row of the next
  likely expansion is prefetched. Scored and expanded share one 2-byte mark
  per node (2 MB at 1M nodes, so it stays in L2; cleared every 32,767
  queries). Scored nodes are compared as one 64-bit integer, the float's bits
  then the id, which is the same strict order for distances that are never
  negative or NaN.
- **Distances** (`cpp/include/bb/distance.h`). On arm64 the squared L2 is
  explicit NEON with 8 accumulators and fused multiply-add, and its final sums
  follow the order clang chose for the earlier portable loop, so every
  distance is bit-identical to the Nov 15 caches (`tests/test_kernel.py` pins
  distances and whole staged traces against that kernel). Other platforms use
  the portable loop. The arithmetic is what the compiler already emitted; the
  speed-up came from the memory and comparison changes above.
- `./.venv/bin/python -m budget_beam.microbench <config>` prints microseconds per
  distance, single thread, for fixed ef, the same list size reached through
  every checkpoint (`staged`, the cost of staged bookkeeping alone), Budget
  Beam and the library references. It is a tuning guide and writes no record.
- A stage known to be the last (`Searcher::finish`) adds nothing to the pile.
  The one-shot rule uses it after its prediction.
- **List curves** (`cpp/include/bb/list_curves.h`). By the order property a
  plain search at list size L continues past a step only while the next node
  to expand ranks within the top L of everything scored so far. One search at
  L = 1024 per test query therefore gives the work and the top-k of a plain
  search at every list size. Fixed ef at any integer ef, and the one-shot rule
  at any list size, are scored offline from them. `tests/test_list_curves.py`
  checks them against fresh searches at every list size on every graph kind.

## Graphs (`index/`, `experiments/setup.py`)

- The config picks the graph: `graph: {kind: hnsw, m: 16, ef_construction: 200}`
  (the default), `graph: {kind: nsg, r: 32}` or
  `graph: {kind: vamana, r: 64, build_l: 100, alpha: 1.2}`. `GRAPH_KINDS` in `setup.py` maps
  each kind to its builder and its reference search.
- Each graph gets its own experiment name (`msmarco1m_nsg`), so graph, traces
  and models are cached apart while the dataset bundle is shared. A cached
  graph whose kind or parameters differ from the config is refused.
- **NSG** is built by Faiss (`IndexNSGFlat`, squared L2, Faiss's defaults apart
  from `r`) and exported as an `N x R` adjacency with `max_level = 0`; the search
  starts at NSG's navigating node. Rows are compacted so padding trails,
  because the kernel stops reading a row at the first `-1`. The build records
  how many nodes the entry cannot reach (`unreachable` in `graph.json`).
- **Reference rows.** Each kind's library searches: hnswlib (timed per query)
  and Faiss HNSW for HNSW, Faiss NSG for NSG. Faiss is timed per whole pass,
  since a Python call per query would cost more than a fast search, so its
  rows have pass means but no per-query times or p99. hnswlib has no NEON
  distances on arm64, so Faiss HNSW (NEON) is the stronger check there. It
  builds its own graph with the same M and efConstruction, is built from the
  vectors the first time it is needed, and is cached as `faiss_hnsw.index`.
  Vamana has no row: the authors' Python package has no macOS build. The
  builder's own index (hnswlib, Faiss NSG) must be on disk. `references:` in a
  config can restrict the rows to the named ones (default: all of them).
- In `timed` the references run at fixed ef's calibrated list size; Faiss HNSW
  then sits at another recall, which its record shows. In `pareto` every
  reference has its own ladder and is read at exactly the target, like a policy.
- Faiss's NSG search seeds its list with the entry's neighbours plus random
  nodes, our kernel only with the entry (random seeding would break the
  order property). In a check on MS MARCO 200K (not a record) the two agreed
  closely at every list size; on synthetic data made of many tight clusters,
  where NSG keeps few edges, the single entry was stranded. The reference row
  reports Faiss's recall, so such a gap shows up in every `timed` run.
- **Vamana** (DiskANN's graph, in memory) is built by `cpp/src/vamana_builder.cpp`,
  a port of the authors' library builder (microsoft/DiskANN, `cpp_main` @ 78256bb,
  `src/index.cpp`), because `diskannpy` ships wheels only for x86-64 Linux and
  Windows. It follows the library, not the paper's pseudocode, where they differ:
  - empty start graph and the medoid (point nearest the centroid) as entry;
    the paper starts from a random R-regular graph;
  - one insertion pass; RobustPrune runs at alpha 1, then 1.2 times higher up
    to the given alpha, which is how the library folds in the paper's two
    passes (alpha = 1, then alpha);
  - alpha applies to squared L2, as the library's L2 has no square root (the
    paper's `d` is Euclidean, so 1.2 here is about 1.1 on the paper's scale);
  - at most 750 pruning candidates; back-edges append freely up to 1.3 R, then
    the receiving node is pruned; a final pass prunes every node to R;
  - one difference from the library: points are inserted in a seeded random
    order (the paper's permutation), not in data order.
- Vamana parameters are the library defaults (`apps/build_memory_index.cpp`:
  R = 64, L = 100, alpha = 1.2). The paper's own 1M in-memory runs differ, and
  its two versions disagree: the NeurIPS proceedings PDF, Section 4.1, page 8,
  says "L = 125, R = 70, C = 3000, alpha = 2"; the authors' copy
  (suhasjs.github.io) says "R = 70, L = 75, alpha = 1.2". Both are one config
  change away.
- **An imported Faiss HNSW graph** (`graph: {kind: faiss_hnsw, ...}` with `graph_import:
  <file under the data directory>`, task G, DECISIONS 60): the authors' `IndexHNSWFlat`
  from the gist1m `baselines` step is parsed in place (`index/faiss_import.py`), never
  built or written. Faiss's layout is ours (2M base slots, M per upper level, its entry
  point and top level), and our descent is Faiss's greedy walk, so the kernel is
  unchanged; rows are copied as stored (both searches stop at a list's first -1). The
  stored vectors must equal the bundle's base; the converted arrays are cached under the
  new experiment's name with the file's size, modification time and graph digest, and a
  changed file is refused (`experiments/graph_import.py`). It has no reference rows.
- A Vamana node can end up with no in-edges (an outlier whose back-edges are
  pruned away later); the library does not repair this, so neither do we.
  `unreachable` in `graph.json` counts such nodes.

## Result size k (task K: `data/truth.py`, `experiments/graph_source.py`)

- Bundles hold exact top-10 ids and the 10th distance. When the config's `k`
  differs, exact top-k ids and k-th distances for the train and test queries are
  computed once by brute force and cached as `$BUDGET_BEAM_DATA/<bundle>_gt_k<k>.npz`,
  with the bundle's name, a digest of its base and queries, and k in the meta
  (a cache whose meta does not match is refused, never replaced). The workspace's
  bundle then carries those arrays, so traces, list curves, calibration, timing,
  disk and cost all score recall at the config's k. At the bundle's own k the
  bundle is used untouched (no cache is written).
- Guards: a workspace refuses a bundle whose ground truth is at another k than
  the config (`require_k`), cached traces at another k or on another grid
  (`check_cached_traces`), and a config whose grid starts below k or whose k is
  outside 1 to 128 (`SearchConfig`, `kMaxK`). The C++ entry points check k and
  that no list size in a schedule is below k: the core's `assert` is compiled out
  in Release builds.
- `graph_from: <experiment>` loads the graph and the reference index files
  read-only from that experiment's cache folder, checks the builder settings as a
  cached graph is checked, and checks that the source's test traces were made on
  this bundle's vectors and queries (their stored distances are recomputed). A
  missing file is an error, never built there. Traces, models, timings and
  records stay under the new name. Records carry `graph_from`; configs without
  it resolve as before (the field is left out while unset).
- Grids (DECISIONS 54): k = 1 keeps the default grid; k = 100 uses L = 100 and the
  default sizes above 100 (11 checkpoints). Fixed ef runs from L = k, the one-shot
  candidates from the first checkpoint, the references from fixed ef's sizes.
- At k = 1, `dk` = `d1` = `d_mid`, so `dk_minus_d1` is 0, `dk_over_d1` 1 and
  `dk_drop` = `d1_drop`; every ratio divides by at least 1e-6, so features stay
  finite. Per-query recall is 0 or 1: the share below 0.8 is one minus the mean,
  so the equal-tail view on it repeats the equal-mean view (the tables say so),
  and recall_p5 is 0 or 1 at every curve point.

## Disk model (G3 tier 1: `ssd.py`, `experiments/disk.py`)

- On a disk index in DiskANN's layout a node's vector and neighbour list sit
  together, so each expansion is one random read of
  `ceil((4 d + 4 + 4 R) / 4096)` blocks: one for MS MARCO (384-d, R <= 64: 1,796
  bytes) and one for GIST1M (960-d, 32 base-layer slots: 3,972 bytes; the committed
  gist1m disk records use 1). A 960-d graph with 64 slots would take two.
- `t_read` is measured by `./.venv/bin/python -m budget_beam.ssd`: uncached random 4 KB
  `pread`s at queue depth 1 (C++, `SsdReader`) on a fresh 2 GB file in the data
  directory, with `F_NOCACHE` on macOS (`O_DIRECT` on Linux). Everything fits in
  RAM, so without the bypass the reads would come from memory; the probe
  re-reads blocks it has read and refuses to write its record if those come
  back at page-cache speed.
- The `disk` step models each query as `cpu + reads x t_read`: `cpu` is the
  measured in-memory service time on the live loop, `reads` the counted ones.
  It times the same knob ladders as `pareto`, at the same six targets with the
  same bracket check, or reuses pareto's per-query timings of those ladders when
  pareto's records and saved timings come from the same commit on a clean tree,
  the same resolved config and the same chip, with the same queries and ladders
  (`experiments/saved_timings.py`; the timings live in the data directory, and
  each disk record says which it used in `timings_from`). It reads latency off
  each curve at exactly the target recall, with paired bootstrap intervals. Speedups are against fixed ef, the
  only plain search with counted reads. The disk speedup lies between the time
  speedup (free reads) and the read speedup (free CPU). Each record also gives
  the share of the read oracle's saving captured (`oracle_expansions`: reads are
  expansions times a constant), and `vs_rule_*` records compare Budget Beam with
  the best other rule in modelled time, CPU time and reads.
- Assumptions, which tier 2 would remove: the distances that steer the search
  are computed in RAM (as from PQ codes in DiskANN), no node is cached, and
  reads are not overlapped (DiskANN's beam width W issues several at once).

### Measured SSD reads (task K1-a: `storage: ssd`, `bb/ssd_searcher.h`, `experiments/storage.py`)

- `msmarco1m_vamana_ssd` is msmarco1m_vamana's graph, traces, models and half-A knobs
  (reused read-only through `graph_from`) with every expansion of a timed search reading
  its node's record from an SSD file (`nodes.bin`, `docs/DATA.md`): one `pread` of the
  record's whole blocks at queue depth 1 with the page cache off (`SsdReader::read`,
  F_NOCACHE), inside the query's timed region, and the neighbour ids taken from the bytes
  read. The search's graph view has `adj = nullptr`, so it cannot read the in-RAM
  adjacency. Real: every node read from the SSD, uncached, on the search path. Not real:
  the walk is steered by full-precision distances from the vectors in RAM, not by
  compressed codes, so it is not a DiskANN reproduction (DiskANN would also rerank with
  the full vectors it read); one SSD, one laptop; no read overlap (DiskANN's beam width);
  no node cache.
- New code only. `SsdSearcher` derives from `Searcher` (so `FeatureExtractor` reads it
  unchanged, one feature code path) and hides `run_stage` / `finish` with copies whose only
  change is the neighbour read; `bb/ssd_runner.h` copies `run_query` and
  `run_query_probed` for it (one template; the timed instantiation has no clock);
  `SsdTimedSearch` copies `TimedSearch`'s two passes. The in-RAM files are unchanged except
  one `friend class SsdSearcher;` in `searcher.h`, which generates no code: every object
  file of the in-RAM kernel builds byte for byte as before (checked on Nov 21 by comparing
  the object files of `searcher`, `runner`, `features`, `timed_search*`, `probed_query` and
  the rest before and after). `timing.time_runs` and `timing.instrumented_pass` pick the
  SSD session for a graph with a node file (`ssd_nodes.SsdGraph`); library references and
  per-query schedules are refused there. Untimed searches (traces, replays, ladder
  placement) stay in RAM: they give the same stops and work, and the tests check it.
- Tests (`tests/test_ssd.py`): for every policy and three knobs on Vamana and NSG the SSD
  search returns the in-RAM search's ids, distances, stop stage, final list and work; the
  instrumented SSD pass stops where the timed one does with the same work and model
  calls; the bytes the device delivers during a pass (macOS `proc_pid_rusage`, counted by
  the OS, not in the loop) equal one record read per expansion; and each expansion's extra
  time stays well above a cached read on a second pass.
- The workspace refuses to run unless the reused traces equal fresh in-RAM traces of
  the first 32 queries of each split bit for bit, the node file matches the graph (layout,
  size, digests), and re-reads of random records do not come back at page-cache speed.
  Every record carries `storage` (file, block, sectors per node, `t_read` of
  `results/ssd/read_4k.json`, the run's cache probe, the reused files' digests).
- Only `pareto`, `tuned_caps_timed` (reading msmarco1m_vamana's committed choice records),
  `timed` and the counted `disk_check` run there; counted steps would repeat
  msmarco1m_vamana's records, and the other timed steps have no SSD path. `disk_check`
  puts the measured ms at each target beside the committed modelled `disk` record at the
  same knobs (ratio, reads, implied ms per read); the two are different runs, so the
  ratios are point estimates with no interval.
- Each query's time is the minimum over 5 passes, as everywhere. With reads in the time,
  that minimum also takes the luckiest read latencies of 5, so it can sit a little below
  `cpu + reads x mean t_read`.

## One code path for features and decisions

- `FeatureExtractor` computes the 21 checkpoint features for both the offline
  traces and the live loop, so the model never sees features computed two ways.
- `bb::frontier_ext` (`bb/frontier_ext.h`, task IMP-C2) reads seven more values from the
  results and pile for one offline ablate row. Only a separate trace entry point
  (`trace_batch_ext`, `_core.trace(..., ext=True)`) calls it; no policy, serving path or
  default trace does, and that trace's features, top-k and work are checked equal to the
  default traces bit for bit.
- Policies decide in C++. Python sweeps a policy's knob by thresholding the
  scores the C++ policy produced. A test asserts that the live loop stops
  exactly where the offline replay says, for every policy.
- A price multiplier per query (`Checkpoint::price_scale`) serves load control
  (set at dequeue) and the ablate step's price rows (DECISIONS 58): the untimed
  batch entry points (`search`, `replay`, `model_calls`) take an optional array
  of one per query, null meaning 1. `run_query` and the timed loop are unchanged.

## Model

- Trained in Python (LightGBM if installed, else scikit-learn), flattened to
  arrays, evaluated in C++ (`cpp/include/bb/forest.h`).
- Budget Beam asks one model for the gain at horizons 1, 2, 4 and 8 stages
  ahead. In step mode it stops evaluating as soon as one horizon is worth the
  price, which gives the same decision as taking the maximum.
- **Default size: 30 trees, 15 leaves.** See the rehearsal below.

## Calibration and evaluation

- Test queries are split into half A (calibration) and half B (reporting).
  Inside A an A1/A2 split measures a safety margin, the same way for every
  policy (`calibrate.py`).
- Fixed `ef` is tuned on a fine grid of list sizes (about 6% apart), not only
  on the checkpoint grid, so it is as strong as it can be.
- Before anything is built, train, half A and half B queries are compared by
  content (`data/checks.py`). A bundle that shares a vector between them is
  refused, and the check is stored in every record.
- The rival rules: `one_shot` (LAET-style) makes one prediction after the first
  stage, then finishes with one plain stage to any integer list size, with no
  pile, features or checkpoints after the prediction. `one_shot_staged` is the
  earlier variant: rounded up to a checkpoint, stepping through every stage.
  `patience` scores the count of checkpoints with an unchanged top-k plus the
  share of the work since it last changed (below 1), so its knob is as dense
  as the others' and whole numbers are the classic rule.
- The oracle rows pick each query's stop with knowledge of the true recall
  (per query, the stage maximizing recall minus price times work); they bound
  what any stopping rule on this schedule could reach. `oracle` prices
  distances, `oracle_expansions` prices expansions, since the cheapest
  allocation in one unit is not the cheapest in the other. Shares of the
  oracle's saving over fixed ef (`oracle_share_dist`, `_exp`, `_reads`) always
  use the oracle priced in that unit.
- **Timing** (`timing.py`, `cpp/include/bb/timed_search.h`) is cold-cache and
  single-threaded. A pass runs one run (a policy at one knob, or a library
  search at one list size) over all queries. Each run gets `reps` passes (5 by
  default), and pass r visits the runs in an order rotated by r × runs / reps.
  Library references are timed in the same passes. A query's time is its
  fastest pass, and a run's time is the mean of those minima (a row timed per
  whole pass uses its fastest pass). Every pass's mean is recorded, with the
  spread from the slowest to the fastest pass.
- **Intervals.** Counted work does not change between passes, so its
  intervals resample queries. Time intervals resample passes and queries
  together: each draw picks passes and queries with replacement, a query's
  time is its fastest drawn pass, and the same draw serves every run, so the
  comparison stays paired (`evaluate.py: Resamples`). Rows timed per whole
  pass vary only with the drawn passes. Records also give the speedup measured
  from each pass alone. A draw in which a curve misses the target is kept as
  an unknown value at both ends of the interval, never dropped; with more than
  about 2.5% of such draws the interval is unbounded (`[estimate, null,
  null]`, "[no interval]"), and `draws_reaching_target` says how often each
  curve reached it. An interval always holds its estimate (DECISIONS 45).
- The `pareto` step runs every policy at a ladder of knobs on half B and
  reads cost at exactly the target recall by interpolating log cost along the
  curve (`evaluate.py: cost_at`), at 0.90, 0.92, 0.95, 0.97, 0.98 and 0.99
  (`curve_targets`; the calibrated steps keep 0.95 and 0.97). The ladder is a
  coarse part (the cheapest knob reaching each of 13 levels from 0.90 to 0.99
  on half A), plus, near each target, the knob closest on each side by its
  recall on half B (compared in float64). Fixed ef and `one_shot`, whose stops
  are integer list sizes, also run at the next point out on each side: the two
  list sizes that bracket the target plus one more each way (the nearest
  distinct recall levels, the cheapest knob of each). Every ladder (policies,
  references and oracles) also holds one knob at least 1 recall point beyond
  the lowest and the highest target, or the end of its knob range if none is
  that far, so that bootstrap draws still reach those targets (DECISIONS 45).
  Budget Beam's ladder ends
  at price 0, which never stops early (the predicted gain is clipped at 0), so
  its curve reaches the end of the grid. Before timing, the step prints its
  number of ladder points and an estimated run time (`experiments/estimate.py`:
  a short pass of each run at its ladder's middle point gives a time per
  distance, applied to the counted distances on B). If a curve has no point within
  0.3 points on some side of a target, the step fails: before timing (offline
  recall equals live recall) and again on the live curves, after writing the
  records. Two cases are limits, not gaps, and are reported instead: a target
  outside a policy's knob range (below its cheapest knob's recall on half B or
  above its most thorough one's; no search starts below the first checkpoint
  or goes past L = 1024), printed "out of range" with no cost; and a target
  whose two nearest candidate knobs are themselves more than 0.3 points apart
  (one integer ef at small ef), printed with its width and "(knob)". Across a
  knob limit, log-linear interpolation is a little below what mixing the two
  knobs would cost. Tables print each bracket. Time speedups are against the fastest plain search at the target
  (fixed ef or a library's own search); counted work is against fixed ef on
  the same graph. Calibrated tables show what a frozen knob delivers; curves
  give the equal-recall comparison.
- Views read off the same curves (`views.py`), each in its own records:
  - Budget Beam against the best other rule (`vs_rule_<target>_<cost>`): per
    target and cost (time, distances, expansions), the other stopping rule
    with the lowest cost there, a paired ratio and its interval; "tie" when
    the interval holds 1. Every rival's ratio is kept.
  - Equal tail (`tail_<target>_<metric>_<policy>`): the level is fixed ef's
    share of queries below 0.8 recall, or its 5th-percentile recall, at the
    target mean recall; each curve's time, distances and expansions are read
    at that level, and the level is re-read in every bootstrap draw. With
    k = 10 a query's recall moves in steps of 0.1, so the 5th percentile is a
    step function of the knob and this view is coarse.
  - Distribution at the target: recall percentiles (1st, 5th, 10th), shares
    below 0.8 and below the target, latency percentiles (p50, p95, p99,
    p99.9) and model calls, read linearly between the two curve points around
    the target.
- Every calibrated table (`offline`, `timed`) reports the share of queries
  below 0.8 recall and below the target and the 1st, 5th and 10th percentile
  of per-query recall, since mean recall hides failed queries; `timed` adds
  latency p50, p95, p99 and p99.9.

## Diagnosis (`diagnosis.py`, `experiments/diagnose.py`)

- The `diagnose` step explains the gap to the oracle offline, on half A only
  (choices about the method must not be made on half B), and times nothing.
- Budget Beam's decision has three parts: the predicted gain, the expected
  extra work (the population's `work_mult`), and four horizons. Replacing the
  gain by the true one, the work by the query's own, or both, gives rules that
  see the future; their share of the oracle's saving splits the gap. With the
  true gain, own work and every horizon the rule is the oracle (tested).
- Stops are compared with the oracle's at the same mean recall: a query's loss
  is its shortfall in the oracle's objective (recall minus price times
  distances), in distances; it is never negative and the losses add up to the
  gap in distances.
- The oracle on other grids comes from the list curves (a staged search paused
  at L has done exactly a plain search's work at L).
- Results and their reading: `docs/DIAGNOSIS.md`.

## Variants (`experiments/variants.py`, task V2a)

- The `variants` step tests changes to Budget Beam offline on half A only, as
  named rows (`v1` is the default), each read at exactly the target on half A
  against fixed ef, the oracle and v1, with paired intervals over half-A queries.
  Records go to `results/<exp>/variants/<row>/`; E4's traces to
  `$BUDGET_BEAM_DATA/<exp>/variants/`. Results and recommendation: `docs/V2.md`.
- Two optional parts of the decision path serve the variants and are off in
  every default model: an output map in `bb::Forest` (one increasing
  piecewise-linear map per checkpoint, applied after the trees' sum; E2) and a
  `scale_free` flag on the Budget Beam policy, which hands the model
  `bb::scale_free(features)` (distance features over `first_mean`; E3). The
  flag is saved with the models (`Models.gain_scale_free`), so a model and its
  policy cannot disagree.

## Tuned variants (`experiments/tuned.py`, `tuned_rows.py`, task V3)

- Two changes to Budget Beam run beside every default row on the default graph,
  each with the rival under the same change (EVAL rule 4; DECISIONS 49):
  - `grid10`: V2a's E4, checkpoints from L = 10, every 2 up to 32, then the default
    grid, with its own gain model fitted on grid-10 traces of the training queries;
    `one_shot_grid10` predicts at L = 10 with a need model fitted on the same traces;
  - `cap256`: v1 with `max_list: 256`; `one_shot_cap256` chooses list sizes up to 256
    with v1's need model.
- A policy may run on traces of its own grid: `plan_ladders` takes rows of (spec,
  test traces), and replay checks, model calls and the estimate use each row's own
  traces. The grid-10 traces of every test query are collected once into
  `$BUDGET_BEAM_DATA/<exp>/tuned/` and checked against the default list curves and
  against V2a's half-A traces. No default cache is written.
- `tuned_pareto` times every pareto row and the tuned rows in the same rotated passes,
  with pareto's ladders, brackets and intervals; `tuned_disk` reuses its timings as
  disk reuses pareto's. Oracles on grid10's grid (`oracle_grid10`,
  `oracle_expansions_grid10`) give grid10's share of its own oracle's saving.
- Beyond pareto's (disk's) fields, the records pair each tuned row with the default
  row it changes and grid10 and cap256 with the best other stopping rule, and give
  each row's p99 and p99.9 latency over fixed ef's at exactly the target. Each
  percentile is read per bootstrap draw (passes and queries, a query's fastest drawn
  pass), linearly between the two curve points around the target, as the
  distribution at the target is.
- A target a tuned row cannot reach is printed "out of range" (cap256 cannot pass
  plain recall at L = 256).
- v1 against the tuned one-shots (task T1): both tuned steps also write
  `v1_vs_<one_shot_cap256|one_shot_grid10>_<target>_<cost>` and
  `v1_vs_any_rule_<target>_<cost>` (v1 against the cheapest of the default rules and both
  tuned one-shots, every rival's ratio kept; references, oracles and Budget Beam's rows
  are not rivals). `tuned_pairs` derives the same records, timing nothing, from the saved
  tuned timings of an earlier commit (`experiments/tuned_pairs.py`, records in
  `results/<exp>/tuned/pairs/{pareto,disk}/`). Its reader accepts a file only if every
  committed tuned curve and disk record names it and shares its commit, chip and config
  on clean trees, today's plan gives the same queries and ladders, and today's code
  recomputes every committed `vs_rule_*`, `vs_v1_*` and `vs_one_shot_*` record of
  tuned/pareto and tuned/disk from it to 1e-9; otherwise it writes nothing (DECISIONS
  51). Disk pairs use the read latency and sectors stored in the tuned/disk records.
- The cap as a knob (`tuned_caps`, `experiments/tuned_caps.py`, task T1): one_shot and
  Budget Beam at every cap of 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512, 768 and
  none (24 to 48 since T1c, DECISIONS 56), counted
  only, nothing timed and no new search (one_shot from the list curves, Budget Beam's
  stops moved to the cap at the latest, as cap256). Per rule and curve target, half A
  picks the cap with the fewest distances at exactly the target among the caps that
  reach it; half B reads that cap at exactly the target in distances and expansions,
  with paired intervals over half-B queries (one-shot at its cap against cap 256 and
  against no cap, v1 against one-shot at its cap, Budget Beam at its cap against
  one-shot at its cap). Every candidate's costs on both halves stay in the record
  (DECISIONS 52), with `no_smaller_cap_reaches`: whether every smaller candidate misses
  the target on half A (the choice is then the smallest cap that reaches it).
- One-shot timed at its chosen caps (`tuned_caps_timed`, `experiments/tuned_caps_timed.py`,
  task T2): `--caps` names caps that a committed `tuned_caps` choice record gave one_shot
  (any other cap is refused before anything runs). one_shot_cap<L> is built as
  one_shot_cap256 is and timed with fixed ef, v1, one_shot and one_shot_cap256 in the same
  passes, with tuned_pareto's functions (no references or oracles, so time is against fixed
  ef). Pairs: v1 against each one-shot row, and against one_shot at the cap each target's
  choice record names, with the rival's p99 over v1's. The committed pareto and
  `tuned/pairs` values are copied beside the re-timed ones. Records in
  `results/<exp>/tuned/caps_timed/`, timings in `tuned_caps_timed_timings.npz` (DECISIONS 57).
- `--best` (task T2b, `experiments/tuned_caps_best.py`): also times one_shot_best, the (row, cap)
  of each committed `tuned/best/choice_<t>_one_shot_best.json` at 0.90 to 0.97, read from the
  records, checked against R1's rival_choice and refitted by T1d's `fit_rules`; rows on another
  grid are reported "not timed (grid <name>)". Pairs v1 and one_shot at the tuned cap with it, each
  beside tuned/best's counted ratio (DECISIONS 62).

## Authors' code (`experiments/baselines.py`, `official/`, task B1, B2)

- The `baselines` step runs DARTH and LAET from the DARTH repository, pinned and
  built outside our core (`scripts/build_baselines.sh`); their pipelines train
  and tune (half A is their validation split), and a driver of ours
  (`baselines/driver/`) calls their own searches with their saved models on half
  B, single thread, per whole pass. Its ids must equal the pipelines'.
- Each method is read against its own codebase's plain HNSW at exactly its
  recall (an integer efSearch ladder placed by bisection, pareto's bracket rule);
  only ratios within their codebase and distance counts are reported. Recall is
  ours, from the returned ids. Differences from our rules: `docs/BASELINES.md`.
- Rows (`official/rows.py`, task B3): DARTH, LAET and DARTH+ at the authors'
  efSearch 500, and each at efSearch 1024, labelled "not the authors' setting";
  `--rows` runs a subset, each row with its own records and cache. A pipeline
  estimated above the memory budget from two small probes of it
  (`official/memory.py`) is not started; its row is recorded as refused.
- The step loads only the bundle (`open_bundle_workspace`) and drops it after
  the export, since their pipelines hold the vectors twice.

## Overhead and cost of the method

- **Model calls** are counted by `Policy::model_calls` (reporting only; the
  live loop never calls it): Budget Beam counts the horizons it evaluates
  before one is worth the price (four when it stops), the recall-target rule
  one per checkpoint, the one-shot rules one per query, patience and fixed ef
  none. `offline` and `pareto` count them along the replayed path.
- **Feature and policy time** come from one instrumented pass per kernel run
  in `timed`, after the timed passes (`timing.instrumented_pass`). It runs
  `run_query_probed` (`cpp/src/probed_query.cpp`), a copy of the timed loop
  with clocks around `FeatureExtractor::extract` and the policy calls. The
  copy is kept in its own file: clocks in the timed loop would add to every
  staged rule's time, and a template over one loop changed the timed code's
  register allocation. Records give each part as a share of the instrumented
  pass's own total (its clocks make it slower), the counts, and whether the
  pass took the same path as the timed one (`instrumented_matches_timed`).
- **Where the staged time goes** (`overhead` step, `experiments/overhead.py`, task IMP-O,
  DECISIONS 65). The instrumented pass clocks features and policy but not the cost of
  pausing and resuming, and its clocks slow it down. The `overhead` step instead times
  arms that end every query of half B where v1 ends it (at v1's committed `timed` knob),
  so all of them count the same distances and return the same top-k (checked per query):
  `plain` (one plain stage to v1's stop list size), `resume` (v1's checkpoints up to it,
  no features or policy), `features` (as resume with `ContinuePolicy`: FeatureExtractor
  at every checkpoint, no model) and `v1`. Differences of neighbouring arms, paired over
  the same passes and queries, give the resume, feature and model parts on the same
  work, with no depth mix (AUDIT section T, cause f). `plain_pile` (schedule [L, L])
  splits resume into the pile's adds plus one seal and the rest (taking from the pile,
  repeated candidates, stage restarts); `v1_timed_path` checks the per-query driver
  (`TimedSearch::run_pass_each`, the same run_query with one schedule per query).
  run_query keeps no pile for a one-stage schedule, so for queries v1 stops at the first
  checkpoint resume is plain and v1's first-stage pile adds land in the model part;
  every part is also given over the queries v1 stops later.
  - First run (msmarco1m, made at efb4aaf, committed in 6f89922, provisional,
    non-quiet; `results/msmarco1m/overhead/`). On the same work v1 costs 1.06x plain
    search's time per distance at 0.95 and at 0.97 (+7.0 us [6.6, 7.4] on 116 us, +9.9
    us [9.0, 10.2] on 168 us). Resume is +3.1% / +3.4% (3.6 / 5.8 us), features +0.9% /
    +0.8% (1.1 / 1.3 us), the model +2.1% / +1.7% (2.4 / 2.9 us). All of resume is the
    pile's adds and seals (plain_pile - plain, +3.8 / +5.9 us). The rest (taking from the
    pile, repeated candidates, stage restarts) is -0.3 us [-0.4, -0.1] / -0.1 us [-0.4,
    0.1]: early stages run with a smaller results heap, which pays for it. The clocks of
    the instrumented pass give features 1.05 / 1.25 us and policy 1.50 / 1.71 us. one_shot
    at its own knob costs 0.96x / 0.97x v1's time per distance (another depth mix, not
    paired work).
  - Changes that could cut resume with every distance, expansion order, trace and stop
    unchanged (not implemented):
    1. Seal a batch lazily. Keep the open batch's closest key as entries are added (one
       comparison per add). At a checkpoint, make the batch a heap only if that key could
       be among the entries taken; otherwise merge it into the next batch. take() returns
       the same entries in the same order, so the results and candidate heaps see the
       same pushes. It saves the make_heap of batches that are never reached, mostly the
       last ones before v1 stops. That is at most the seal share of the 3.8 / 5.9 us;
       the run does not split adds from seals.
    2. Push no repeated candidates. A pile entry that was evicted from the results is
       still in the candidates heap, so widening pushes it again and the copy is popped
       and skipped later. A third mark state per epoch ("in candidates") would skip that
       push. Pops return the same nodes in the same order, and features never read the
       candidates. The saving is bounded by resume_rest, which measured at most 0 (-0.3
       / -0.1 us), so it is expected to be under 0.3% and is likely not worth the
       smaller epoch range.
    The add itself (one 8-byte store per scored node that misses the results) is the
    floor of a pile that never re-scores a node.
- **Cost of the method** (`cost` step): wall-clock time on this machine of
  exact ground truth for training and half-A queries, traces of both, fixed
  ef's own calibration (list curves on half A), and training each model; the
  query counts; and each forest's trees, leaves, nodes and bytes. Each piece
  is recomputed and checked against the cache, so the numbers do not depend
  on when the cache was built.

## Server (`cpp/src/server.cpp`)

- Worker threads share one FIFO queue; each has its own scratch memory.
- The dispatcher releases requests on a fixed timetable (open loop) and
  latency is measured from the scheduled arrival, so queueing delay counts.
- Load control: a query's price is scaled by `1 + load_gain * backlog / workers`
  at dequeue time.
- Workers poll the queue instead of sleeping on a condition variable, so
  wake-up delay is not counted as latency.
- Load levels are fractions of the capacity measured with all workers
  saturated (`experiments/loaded.py`), not of one idle worker's speed.
- Equal recall under load: fixed ef keeps its knob from half A. Budget Beam
  starts from its own knob from half A, and its price is lowered (never
  raised) until its recall on the requests served at every load level and
  seed is at least fixed ef's on the same requests. The seed fixes which
  queries a run serves, and without load control a stop does not depend on
  load, so this is known before the runs. The step fails if a level still
  comes out below. The load-control row starts from the same knob and gives
  up recall under load by design; its gap is reported.

## Rehearsal on synthetic data (not a result)

200K synthetic 384-dimensional vectors, 2-core cloud sandbox, 2,500 reporting
queries. Counted savings were 1.12x (95% target) and 1.24 to 1.28x (97%).

| Gain model | Cost per call | Timed speedup at 95% | at 97% |
| --- | --- | --- | --- |
| 200 trees, 63 leaves (pilot size) | 7.4 us | 0.63x | 0.74x |
| 60 trees, 15 leaves | 0.76 us | 1.00x | 1.25x |
| 30 trees, 15 leaves | 0.35 us | 1.08x | 1.27x |
| 12 trees, 7 leaves | 0.11 us | 1.12x | 1.35x |

The fixed-`ef` query took about 30 to 46 us here, roughly ten times faster
than the pilot's Numba kernel. At that speed the pilot-size model costs more
than it saves; a small model keeps the whole counted saving. The pilot's
replay timing could not have shown this. Rerun `model_size` on real data
before trusting the default.
