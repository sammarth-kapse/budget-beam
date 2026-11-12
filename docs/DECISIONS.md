# Decision log

| # | Date | Decision | Why |
| --- | --- | --- | --- |
| 1 | 2026-11-11 | Search core in C++, everything offline in Python | A credible baseline needs production speed; threads are real; hnswlib is the reference |
| 2 | 2026-11-11 | Second dataset: MS MARCO passages, 1M subset | Best-known retrieval benchmark with real queries |
| 3 | 2026-11-12 | Own kernel over exported flat graphs, with hnswlib as builder and as timing reference | One kernel serves HNSW, NSG and Vamana; full control of checkpoints; speed is verified against hnswlib each run |
| 4 | 2026-11-12 | Staged search with an unsorted pile, not "one wide search stopped early" | A wide beam costs heap work on every scored node from the first step; easy queries, the majority, would pay for it |
| 5 | 2026-11-12 | Decisions and features have one implementation, in C++ | The pilot timed a replay of decisions made elsewhere; parity between live loop and replay is now a test |
| 6 | 2026-11-12 | Fixed `ef` is tuned on a fine grid of list sizes | The checkpoint grid is too coarse to match recall; a weak baseline would inflate our speedup |
| 7 | 2026-11-12 | Default gain model is 30 trees with 15 leaves | The pilot-size model cost more time than it saved on a fast kernel (see `DESIGN.md`) |
| 8 | 2026-11-12 | No Faiss dependency | hnswlib builds the graph; NumPy computes exact ground truth |
| 9 | 2026-11-12 | Results and candidates are heaps, not a sorted array; distance uses 32 partial sums | On MS MARCO 1M deep searches cost far more per distance than shallow ones, and the kernel trailed hnswlib on Apple Silicon |
