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
python -m budget_beam.cli configs/msmarco1m_k1.yaml --steps offline   # ground truth, traces, models
```

## ESCI 200K (the pilot's data)

Needs `esci_bge-small.npz` from the team drive (bge-small embeddings of 200K
product titles and 25K shopping queries).

```bash
python -m budget_beam.data.esci /path/to/esci_bge-small.npz --name esci200k
python -m budget_beam.cli configs/esci200k.yaml --steps offline timed loaded model_size
```

## MS MARCO 1M

```bash
pip install sentence-transformers datasets
python scripts/embed_msmarco.py --passages 1000000 --device mps
python -m budget_beam.cli configs/msmarco1m.yaml --steps offline timed loaded
```

The embedding script has not been run yet; see the note at its top.

NSG graph over the same bundle (needs `pip install faiss-cpu`). It caches under
its own name, `msmarco1m_nsg`:

```bash
python -m budget_beam.cli configs/msmarco1m_nsg.yaml --steps offline timed pareto loaded
```

Vamana graph over the same bundle (no extra dependency; cached as `msmarco1m_vamana`):

```bash
python -m budget_beam.cli configs/msmarco1m_vamana.yaml --steps offline timed pareto loaded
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
dataset names changed, so the default pipeline runs unchanged; the 1M point of the
trend is the committed msmarco1m record. The older local `msmarco200k` bundle is a
different sample with different queries and is not part of this trend.

```bash
PYTHONPATH=python python scripts/subset_bundle.py msmarco1m 250000 --name msmarco250k
PYTHONPATH=python python scripts/subset_bundle.py msmarco1m 500000 --name msmarco500k
python -m budget_beam.cli configs/msmarco250k.yaml --steps offline pareto
python -m budget_beam.cli configs/msmarco500k.yaml --steps offline pareto
```

Disk latency model (G3 tier 1): measure one uncached SSD read once per machine,
then run the `disk` step on any experiment:

```bash
python -m budget_beam.ssd
python -m budget_beam.cli configs/msmarco1m_vamana.yaml --steps disk
```
Memory: 1M vectors at 384 dimensions is 1.5 GB, and hnswlib holds a second copy
while building.

## GIST1M (TEXMEX, 960-d)

Raw GIST descriptors, not unit length; distances are squared L2 as everywhere.
The official query set has only 1,000 queries, so train (20K) and test (5K)
queries are disjoint samples (seed 0) of the 500K learn set, drawn only from
learn vectors that occur once: every vector the learn set repeats is dropped
(all its copies), since repeats put one vector in two query sets. The official
queries only check the import: the loader stops if the official ground truth
disagrees with our exact search on the first 100 of them.

```bash
mkdir -p "${BUDGET_BEAM_DATA:-data}/raw" && cd "${BUDGET_BEAM_DATA:-data}/raw"
curl -O ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz && tar xzf gist.tar.gz && cd -
PYTHONPATH=python python -m budget_beam.data.gist "${BUDGET_BEAM_DATA:-data}/raw/gist" --name gist1m
python -m budget_beam.cli configs/gist1m.yaml --steps offline timed pareto loaded
```

Memory: the base vectors are 3.8 GB; the HNSW build holds a second copy (about
8 GB peak). Close other apps.

The `timed` and `pareto` steps hold hnswlib's index and Faiss's HNSW index (about
4 GB each on GIST1M) beside the vectors, about 12 GB in all. The Faiss index is
built the first time a step needs it and cached as `faiss_hnsw.index`. If memory
pressure shows (Activity Monitor), time one reference at a time with, for example,
`references: [faiss_hnsw_reference]` in the config. The records show which ones ran.

## Export for other codebases (`.fvecs` / `.ivecs`)

DARTH and LAET read the TEXMEX formats. This writes a bundle's base, train and
test queries and exact top-k ids to `$BUDGET_BEAM_DATA/<name>_fvecs/`:

```bash
PYTHONPATH=python python scripts/export_fvecs.py gist1m
```

## Synthetic

`configs/smoke.yaml` (30K vectors) and `configs/dryrun.yaml` (200K) generate
their own data. They test the pipeline; their numbers are not results.
