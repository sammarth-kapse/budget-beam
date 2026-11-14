# Data

Datasets live in `$BUDGET_BEAM_DATA` as a bundle: `<name>.npz` (base vectors,
train and test queries, exact top-k, exact k-th distances) plus `<name>.json`.
Graphs, traces and models are cached in `$BUDGET_BEAM_DATA/<experiment>/` and
rebuilt only if missing. Delete a file to recompute it.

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

Disk latency model (G3 tier 1): measure one uncached SSD read once per machine,
then run the `disk` step on any experiment:

```bash
python -m budget_beam.ssd
python -m budget_beam.cli configs/msmarco1m_vamana.yaml --steps disk
```
Memory: 1M vectors at 384 dimensions is 1.5 GB, and hnswlib holds a second copy
while building.

## Synthetic

`configs/smoke.yaml` (30K vectors) and `configs/dryrun.yaml` (200K) generate
their own data. They test the pipeline; their numbers are not results.
