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
- **Pile**: scored nodes that fell out of the results, appended unsorted.
  Widening selects the closest pile entries (`nth_element`), so no distance is
  ever computed twice.
- A small sorted array of the top `k` is kept on the side, so a checkpoint
  never has to sort the heap.
- The first kernel used a sorted array instead of heaps. Inserts shifted
  kilobytes of memory at large list sizes, which made deep searches far more
  expensive per distance than shallow ones (seen on MS MARCO 1M).
- Fixed-`ef` runs skip the pile entirely, so the baseline pays for nothing it
  does not use. On the same graph it runs as fast as hnswlib's own search
  (the `hnswlib_reference` row of the `timed` step checks this every run).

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
- **Reference rows.** Each kind's library search runs at the fixed baseline's
  list size: hnswlib for HNSW (timed per query), Faiss for NSG (timed per
  whole pass, since a Python call per query would cost more than a fast search,
  so that row has a mean but no p99). Vamana has no row: the authors' Python
  package has no macOS build. A kind with a library search must have it on disk.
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
- A Vamana node can end up with no in-edges (an outlier whose back-edges are
  pruned away later); the library does not repair this, so neither do we.
  `unreachable` in `graph.json` counts such nodes.

## Disk model (G3 tier 1: `ssd.py`, `experiments/disk.py`)

- On a disk index in DiskANN's layout a node's vector and neighbour list sit
  together, so each expansion is one random read of
  `ceil((4 d + 4 + 4 R) / 4096)` blocks: one for MS MARCO (384-d, R <= 64),
  two for GIST1M (960-d).
- `t_read` is measured by `python -m budget_beam.ssd`: uncached random 4 KB
  `pread`s at queue depth 1 (C++, `SsdReader`) on a fresh 2 GB file in the data
  directory, with `F_NOCACHE` on macOS (`O_DIRECT` on Linux). Everything fits in
  RAM, so without the bypass the reads would come from memory; the probe
  re-reads blocks it has read and refuses to write its record if those come
  back at page-cache speed.
- The `disk` step models each query as `cpu + reads x t_read`: `cpu` is the
  measured in-memory service time on the live loop, `reads` the counted ones.
  It times the same knob ladders as `pareto` and reads latency off each curve
  at exactly the target recall, with paired bootstrap intervals. The disk
  speedup lies between the time speedup (free reads) and the read speedup
  (free CPU).
- Assumptions, which tier 2 would remove: the distances that steer the search
  are computed in RAM (as from PQ codes in DiskANN), no node is cached, and
  reads are not overlapped (DiskANN's beam width W issues several at once).

## One code path for features and decisions

- `FeatureExtractor` computes the 21 checkpoint features for both the offline
  traces and the live loop, so the model never sees features computed two ways.
- Policies decide in C++. Python sweeps a policy's knob by thresholding the
  scores the C++ policy produced. A test asserts that the live loop stops
  exactly where the offline replay says, for every policy.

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
- Speedups are paired over queries and come with a bootstrap 95% interval.
- The oracle row picks each query's stop with knowledge of the true recall;
  it bounds what any stopping rule on this schedule could reach.
- Timing is cold-cache and single-threaded: each pass runs one policy over
  all queries, and a query's time is its minimum over `reps` passes
  (`runner.cpp: time_batch`).
- The `pareto` step runs every policy at a ladder of knobs (picked on A,
  measured on B) and reads cost at exactly the target recall by interpolating
  log cost along the curve (`evaluate.py: cost_at`). Calibrated tables show
  what a frozen knob delivers; curves give the equal-recall comparison.
- Every table also reports the share of queries below 0.8 recall and below
  the target, since mean recall hides failed queries.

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
