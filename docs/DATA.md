# Data

Datasets live in `$BUDGET_BEAM_DATA` as a bundle: `<name>.npz` (base vectors,
train and test queries, exact top-k, exact k-th distances) plus `<name>.json`.
Graphs, traces and models are cached in `$BUDGET_BEAM_DATA/<experiment>/` and
rebuilt only if missing. Delete a file to recompute it. Test traces cached before
list curves existed get them added on first load (one search per test query).

Every load compares train, half A and half B queries by content and refuses a
bundle that shares a vector between them.

Bundles hold exact ground truth at k = 10. An experiment at another k (task K)
computes exact top-k ids and k-th distances for its train and test queries once
and caches them as `$BUDGET_BEAM_DATA/<bundle>_gt_k<k>.npz` (meta: bundle name,
digest of its base and queries, k); a cache that does not match its bundle is
refused, so move it away to recompute. Brute force over 25K queries took about
4 min (msmarco1m) and 5 min (gist1m) at k = 100, estimated from 200 queries.
A config with `graph_from: <experiment>` reads the graph, `hnswlib.bin` and
`faiss_hnsw.index` from that experiment's folder without writing there; its own
traces and models go under its own name.

```bash
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_k1.yaml --steps offline   # ground truth, traces, models
```

The `censored` step (task K-cens, DECISIONS 68) counts one_shot's censored need labels
(training queries never at recall 1 within the last list size) from the cached
`traces_train.npz` only, into `results/<exp>/censored/one_shot_label.json`; it builds
nothing and refuses when the traces are missing (seconds):

```bash
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_k100.yaml --steps censored
```

## ESCI 200K (the pilot's data)

Needs `esci_bge-small.npz` from the team drive (bge-small embeddings of 200K
product titles and 25K shopping queries).

```bash
./.venv/bin/python -m budget_beam.data.esci /path/to/esci_bge-small.npz --name esci200k
./.venv/bin/python -m budget_beam.cli configs/esci200k.yaml --steps offline timed loaded model_size
```

## MS MARCO 1M

```bash
./.venv/bin/python -m pip install sentence-transformers datasets
./.venv/bin/python scripts/embed_msmarco.py --passages 1000000 --device mps
./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps offline timed loaded
```

The bundle's `msmarco1m.json` names this script's recipe (source BeIR/msmarco, model
BAAI/bge-small-en-v1.5, its query prefix, sample seed 0, normalised; the user's facts of
Nov 18). Whether the bundle was built exactly this way is checked by
`scripts/fresh_msmarco_queries.py` (below), which re-embeds the bundle's query rows.

### Fresh test queries and the holdout step (task F)

`msmarco1m_fresh` is a holdout file: 10,000 MS MARCO queries no step has built,
trained or calibrated on, for the `holdout` step (DECISIONS 66).

1. The bundle's query rows are rebuilt as `embed_msmarco.py` drew them
   (`numpy.random.default_rng(0)`: the passage rows first, then 25,000 train + test
   query rows), their texts are embedded again with the recipe (float32, unit length)
   and compared row by row with the bundle's train then test vectors. Below 99% of
   rows at cosine >= 0.9999 the script stops and writes no queries. (`embed_msmarco.py`
   cached its shards as float16, so the share whose float16 rounding equals the
   bundle's vector bit for bit is recorded too.)
2. The pool: `default_rng(1)`'s permutation of the queries split's other rows, walked
   in order; a row is kept when its text, lower-cased with whitespace runs made one
   space, equals no bundle query's and no kept row's, until 10,000 are kept.
3. `$BUDGET_BEAM_DATA/msmarco1m_fresh.npz` holds the vectors (float32), exact top-10
   ids and k-th distances against the bundle's base, each query's cosine to its
   nearest training query, the pool row ids and query ids; `.json` the source,
   recipe, seeds, recipe check, the bundle's digest, the pool row ids and the share of
   half A, half B and the fresh set whose nearest training query has cosine >= 0.98.
   The file is written once; the script refuses to overwrite it.

Embeddings are cached in `$BUDGET_BEAM_DATA/msmarco1m_fresh_shards/` (5,000 texts a
shard, each with a digest of its texts), so an interrupted run resumes.

```bash
./.venv/bin/python -m pip install sentence-transformers datasets
PYTHONPATH=python ./.venv/bin/python scripts/fresh_msmarco_queries.py --device mps
./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps holdout
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_nsg.yaml --steps holdout
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_vamana.yaml --steps holdout
```

The `holdout` step reads the file named by the config's `holdout: {name: ...}` (the
three MS MARCO configs name `msmarco1m_fresh`, `configs/gist1m.yaml` names
`gist1m_official`; the key is never written into records' config). It refuses a file of another bundle (digest), another k, or one that shares
a vector with train, half A or half B, and checks the file's exact k-th distances on
its first 200 queries. It traces the holdout queries once on the frozen graph, with
list curves, into `$BUDGET_BEAM_DATA/<experiment>/holdout/traces_<name>.npz` (stamped
with the file's digest; move it away to trace again), and writes
`results/<experiment>/holdout/<name>/`. It counts its runs there and refuses a second
without `--again`.

NSG graph over the same bundle (needs `./.venv/bin/python -m pip install faiss-cpu`). It caches under
its own name, `msmarco1m_nsg`:

```bash
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_nsg.yaml --steps offline timed pareto loaded
```

Vamana graph over the same bundle (no extra dependency; cached as `msmarco1m_vamana`):

```bash
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_vamana.yaml --steps offline timed pareto loaded
```

### Corpus-size subsets (task E3)

`msmarco250k` and `msmarco500k` are nested subsets of the `msmarco1m` bundle, for the
corpus-size trend. The base is the first N rows of one fixed permutation of the 1M
base rows (`numpy.random.default_rng(0)`), never a prefix of the file, so the 250K
base is the first 250K rows of the 500K base. Train and test queries are msmarco1m's,
unchanged (the same half A and half B at every size); exact ground truth is recomputed
on each subset. The bundle's meta records the source, the seed, N and a digest of the
chosen row ids (`python/budget_beam/data/subset.py`). The script refuses to overwrite
a bundle. The configs are `configs/msmarco1m.yaml` with only the experiment and
dataset names changed (and no `holdout` key: the holdout file belongs to the 1M bundle),
so the default pipeline runs unchanged; the 1M point of the
trend is the committed msmarco1m record. The older local `msmarco200k` bundle is a
different sample with different queries and is not part of this trend.

```bash
PYTHONPATH=python ./.venv/bin/python scripts/subset_bundle.py msmarco1m 250000 --name msmarco250k
PYTHONPATH=python ./.venv/bin/python scripts/subset_bundle.py msmarco1m 500000 --name msmarco500k
./.venv/bin/python -m budget_beam.cli configs/msmarco250k.yaml --steps offline pareto
./.venv/bin/python -m budget_beam.cli configs/msmarco500k.yaml --steps offline pareto
```

Disk latency model (G3 tier 1): measure one uncached SSD read once per machine,
then run the `disk` step on any experiment:

```bash
./.venv/bin/python -m budget_beam.ssd
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_vamana.yaml --steps disk
```

### Node file of the SSD experiment (task K1-a)

`msmarco1m_vamana_ssd` (`storage: ssd`, DECISIONS 69) searches msmarco1m_vamana's graph
with every expansion reading its node's record from
`$BUDGET_BEAM_DATA/msmarco1m_vamana_ssd/nodes.bin`. The file holds one record per node in
DiskANN's record layout (float32 vector, uint32 neighbour count, uint32 neighbour ids),
padded to whole 4 KB blocks: 384 x 4 + 4 + 64 x 4 = 1,796 bytes, so one block per node and
1,000,000 x 4,096 = 4,096,000,000 bytes (3.81 GiB). Node v starts at byte v x 4,096 (no
header block, one node per block; DiskANN packs small records several to a block).
`nodes.json` beside it holds the layout, sha256 digests of the graph's adjacency and
vectors (checked whenever the experiment opens the file, which refuses a mismatch), and
the writer's checks. It is written once with the page cache off (F_NOCACHE,
block-aligned buffers, fsync), read back uncached and compared with the graph record by
record (and 1,000 records through the search's own parser), then probed: re-reads must
not come back at page-cache speed. The writer refuses to overwrite. Written on Nov 21 in
6.1 s wall (1.5 s writing, 2.3 s checking); uncached reads p50 0.077 ms. It needs only the
bundle and msmarco1m_vamana's graph:

```bash
./.venv/bin/python -m budget_beam.ssd_nodes configs/msmarco1m_vamana_ssd.yaml
```

To delete it (nothing else depends on it; the experiment refuses to open without it):
`rm $BUDGET_BEAM_DATA/msmarco1m_vamana_ssd/nodes.bin $BUDGET_BEAM_DATA/msmarco1m_vamana_ssd/nodes.json`.
The folder also receives the experiment's saved timings (`pareto_timings.npz`,
`tuned_caps_timed_timings.npz`); its traces and models are msmarco1m_vamana's, read in
place and never copied.

Memory: 1M vectors at 384 dimensions is 1.5 GB, and hnswlib holds a second copy
while building.

## Larger embeddings (bge-base, bge-large)

Task EB1 (DECISIONS 71): `msmarco1m_bgebase` (BAAI/bge-base-en-v1.5, 768-d) and
`msmarco1m_bgelarge` (BAAI/bge-large-en-v1.5, 1024-d) hold msmarco1m's passages and
queries row for row, embedded with the larger model. Everything else is msmarco1m's
recipe: the same `default_rng(0)` draw, the query prefix (none on passages),
`normalize_embeddings=True`, 50,000-text shards stored as float16 and widened to
float32. Exact ground truth is computed for the new vectors.

`scripts/embed_msmarco.py --model bge-base|bge-large` needs an explicit `--name` other
than `msmarco1m` and refuses to write over any existing bundle. Before it embeds
anything in full it checks that this draw is msmarco1m's and stops with nothing
written if either check fails:

1. the drawn query rows' digest (and the corpus and query split sizes) against
   `bundle_rows` in `$BUDGET_BEAM_DATA/msmarco1m_fresh.json`;
2. 2,000 passage rows spread evenly over the drawn sample (positions
   floor(i x 1,000,000 / 2,000)) re-embedded with bge-small against msmarco1m's base rows
   at those positions: at least 99% at cosine >= 0.9999 (`fresh.recipe_check`; the
   float16-exact share is recorded too).

Both results, the model, dim, prefix, seed, a dtype note, digests of the passage and
query rows, the device, commit and dirty flag go into the bundle's `.json`. Shards are
cached in `$BUDGET_BEAM_DATA/<name>_shards/`, each with a stamp (model, texts digest, n,
dtype); a shard whose stamp names another model or other texts stops the run, and
unstamped shards (msmarco1m's, from before stamps) are read only for bge-small.
`--probe [N]` embeds N passages (default 2,000) with the chosen model, prints passages
per second and the hours for 1,000,000 passages + 25,000 queries at that rate, and
writes nothing.

```bash
./.venv/bin/python -m pip install sentence-transformers datasets
PYTHONPATH=python ./.venv/bin/python scripts/embed_msmarco.py --model bge-base --name msmarco1m_bgebase --probe --device mps
caffeinate -i env PYTHONPATH=python ./.venv/bin/python scripts/embed_msmarco.py --model bge-base --name msmarco1m_bgebase --device mps
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_bgebase.yaml --steps offline
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_bgebase_nsg.yaml --steps offline
./.venv/bin/python -m budget_beam.cli configs/msmarco1m_bgebase_vamana.yaml --steps offline
```

bge-large is the same with `--model bge-large --name msmarco1m_bgelarge` and the
`msmarco1m_bgelarge*.yaml` configs. These six configs are msmarco1m.yaml,
msmarco1m_nsg.yaml and msmarco1m_vamana.yaml with only the experiment and dataset names
changed and no `holdout` key (msmarco1m_fresh belongs to the bge-small bundle); both HNSW
configs (bge-base since EB1b, DECISIONS 72, and bge-large) also keep only the Faiss
reference (`references: [faiss_hnsw_reference]`), as gist1m does. Nothing is tuned for the
new data. Runs on these bundles are not paired with bge-small's.

Built so far: bge-base (records: `offline` on all three graphs, committed in 76cb72f;
`pareto` on NSG and Vamana and `tuned_caps` and `diagnose` on all three, quiet run 1 of
Nov 25, committed in 239c81a to 76301ae; no timed record on HNSW). bge-large is not built.

Memory: the base vectors are 3.1 GB at 768-d and 4.1 GB at 1024-d (float32), and the
graph build holds a second copy. GIST1M at 960-d (3.8 GB, about 8 GB peak while the HNSW
graph is built, about 12 GB with both HNSW references in `timed` and `pareto`) is the
nearest known case; bge-large is above it, hence one reference. On Nov 24 bge-base's HNSW
`pareto` plan with both references pushed the 16 GB Mac into 6.3 GB of swap, so it keeps one
too (DECISIONS 72). Close other apps. The
bge-small check of step 2 also loads msmarco1m's base (1.5 GB) once, before the full
embedding starts.

## GIST1M (TEXMEX, 960-d)

Raw GIST descriptors, not unit length; distances are squared L2 as everywhere.
The official query set has only 1,000 queries, so train (20K) and test (5K)
queries are disjoint samples (seed 0) of the 500K learn set, drawn only from
learn vectors that occur once: every vector the learn set repeats is dropped
(all its copies), since repeats put one vector in two query sets. At import the
official queries only check the files: the loader stops if the official ground
truth disagrees with our exact search on the first 100 of them. They are no
bundle query, so they serve as a holdout set (task O, below).

```bash
mkdir -p "${BUDGET_BEAM_DATA:-data}/raw" && cd "${BUDGET_BEAM_DATA:-data}/raw"
curl -O ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz && tar xzf gist.tar.gz && cd -
PYTHONPATH=python ./.venv/bin/python -m budget_beam.data.gist "${BUDGET_BEAM_DATA:-data}/raw/gist" --name gist1m
./.venv/bin/python -m budget_beam.cli configs/gist1m.yaml --steps offline timed pareto loaded
```

Memory: the base vectors are 3.8 GB; the HNSW build holds a second copy (about
8 GB peak). Close other apps.

### Official queries as a holdout set (task O)

`gist1m_official` is a holdout file for the `holdout` step (DECISIONS 67): GIST1M's
official 1,000 queries (`gist_query.fvecs`), which no step has built, trained or
calibrated on. The bundle's train and test queries all come from `gist_learn.fvecs`;
the official queries come from their own file, so they may differ from half B in
distribution (a shift, not only unseen queries of the same distribution).

`scripts/gist1m_official_queries.py` reads the raw folder (default
`$BUDGET_BEAM_DATA/raw/gist`) and:

1. checks that the bundle's base is `gist_base.fvecs` row for row (the official
   ground truth is against it);
2. drops every official query equal by content (float32 bytes) to a bundle train or
   test query, and records how many and which official rows; repeats inside the
   official set are kept and counted; it also counts kept queries equal to some learn
   vector (information);
3. computes exact top-10 ids and k-th distances against the base and checks them
   against `gist_groundtruth.ivecs`: the share of queries whose top-10 id sets match,
   and the tie-aware recall of the official ids, which must reach 0.99 (as at import)
   or nothing is written;
4. writes `$BUDGET_BEAM_DATA/gist1m_official.npz` / `.json` with
   `data/holdout.make_holdout` (nearest-training-query cosines, near-train shares of
   half A, half B and the official set; `official_rows` holds each kept query's row
   in `gist_query.fvecs`). The file is written once; the script refuses to overwrite it.

Written at ba8c332 (36 s): 999 of 1,000 kept (official row 36 equals a train query),
997 distinct, top-10 ids match on 99.2% of queries (991 of 999; the other 8 differ only
by ties at the 10th distance, tie-aware recall 1.0), nearest training query at cosine
>= 0.98 for 0.00% of the official queries against 0.24% of half A and 0.44% of half B.

```bash
PYTHONPATH=python ./.venv/bin/python scripts/gist1m_official_queries.py   # done once; refuses to overwrite
./.venv/bin/python -m budget_beam.cli configs/gist1m.yaml --steps holdout
```

The `timed` and `pareto` steps hold hnswlib's index and Faiss's HNSW index (about
4 GB each on GIST1M) beside the vectors, about 12 GB in all. The Faiss index is
built the first time a step needs it and cached as `faiss_hnsw.index`. If memory
pressure shows (Activity Monitor), time one reference at a time with, for example,
`references: [faiss_hnsw_reference]` in the config. The records show which ones ran.

## Export for other codebases (`.fvecs` / `.ivecs`)

DARTH and LAET read the TEXMEX formats. This writes a bundle's base, train and
test queries and exact top-k ids to `$BUDGET_BEAM_DATA/<name>_fvecs/`:

```bash
PYTHONPATH=python ./.venv/bin/python scripts/export_fvecs.py gist1m
```

## Synthetic

`configs/smoke.yaml` (30K vectors) and `configs/dryrun.yaml` (200K) generate
their own data. They test the pipeline; their numbers are not results.
