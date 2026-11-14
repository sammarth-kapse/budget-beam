
## Machine limits (MacBook Pro, 16 GB RAM, 8 P-cores)

- Keep peak memory under about 10 GB. During an HNSW build the vectors exist twice (our array and hnswlib's copy); check that `GraphIndex` does not hold a third.
- MS MARCO (384-d, 1.5 GB per million vectors): E3 sweep is 250K / 500K / 1M / 2M. 2M fits (about 7 GB peak) but needs 1M more passages embedded with `scripts/embed_msmarco.py`; do it only if the 250K-1M trend is worth extending. 4M does not fit.
- GIST1M (960-d, 3.8 GB of vectors): about 8 GB peak at build. Fits with other apps closed; build once, cache, and free the hnswlib index before tracing.
- Vamana R = 64 at 1M: 256 MB of adjacency, no issue.
- Disk mode (G3 tier 2): the data fits in RAM, so reads must bypass the page cache (`F_NOCACHE`), otherwise the measurement means nothing.
