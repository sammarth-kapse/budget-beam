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
| 10 | 2026-11-12 | Timing is cold-cache: each pass runs one policy over all queries; a query's time is its minimum over passes | Repeating one query back to back warms the cache and flattered deep searches |
| 11 | 2026-11-12 | Server capacity is measured at saturation with all workers; workers poll the queue | Capacity taken from one idle worker mis-scaled the load levels; condition-variable wake-ups added latency unrelated to search |
| 12 | 2026-11-13 | Budget Beam advances one checkpoint at a time (no jump) | Jumping to the best look-ahead tied on time (1.47x vs 1.48x at 95%, 1.64x vs 1.65x at 97%) and saved under 0.3 model calls per query |
| 13 | 2026-11-13 | The price charges distance computations, not time | Time pricing tied on MS MARCO 1M; distance counts do not depend on the machine |
| 14 | 2026-11-13 | No list-size cap by default | A cap of 256 cut p99 from 1.83 to 1.35 ms at 97% but cut the mean speedup from 1.65x to 1.53x; kept as an option (`budget_beam: {max_list: ...}`) |
| 15 | 2026-11-14 | Headline speedups are read off recall-cost curves at exactly equal recall (`pareto` step) | Calibrated knobs match recall only within 0.5 points, which can move a speedup by several percent |
| 16 | 2026-11-14 | Tables report the share of queries below 0.8 recall and below the target | Mean recall hides failed queries; DARTH is judged per query |
| 17 | 2026-11-14 | The graph kind is a config field; each graph has its own experiment name; the reference row is the graph library's own search (hnswlib for HNSW, Faiss for NSG) and is skipped only for a kind that has none | One pipeline serves every graph; separate names keep caches from mixing; the baseline stays checked against the strongest search for that graph |
| 18 | 2026-11-14 | NSG is built with Faiss (`IndexNSGFlat`, R = 32, Faiss defaults otherwise), searched by our kernel from the navigating node only | Faiss is a maintained NSG builder; seeding with random nodes as Faiss's search does would make the first moves depend on the list size |
| 19 | 2026-11-14 | The kernel orders scored nodes by (distance, node id), not distance alone | An exact distance tie at the list boundary made a resumed search differ from a fresh one (found on a synthetic NSG test graph); a strict order makes the order property hold with ties |
| 20 | 2026-11-14 | Vamana is built by our C++ port of the DiskANN library builder (Route B), not by `diskannpy` (Route A) | `diskannpy` 0.4-0.7 ships only x86-64 Linux and Windows wheels and no source distribution; porting the library, not the paper's pseudocode, keeps the graph the authors' code would build |
| 21 | 2026-11-14 | Vamana uses the library defaults R = 64, L = 100, alpha = 1.2 (squared L2) and has no reference row | These are what the authors' builder does by default; the paper's runs used other values (DESIGN.md); no library search runs on macOS, and the kernel is the one checked against hnswlib and Faiss on the other graphs |
| 22 | 2026-11-14 | Disk tier 1 is a latency model, `cpu + reads x t_read`, read off the pareto ladders at equal recall; `t_read` is a measured uncached 4 KB read at queue depth 1 | Shows whether the read savings carry to a disk index before building one (tier 2); measuring with the page cache bypassed is the only way the number means anything when the data fits in RAM |
| 23 | 2026-11-14 | GIST1M train and test queries are disjoint samples of its learn set (20K / 5K, seed 0); vectors stay raw (not normalized) | The 1,000 official queries are too few to train on, calibrate on half A and report on half B; GIST is conventionally searched by L2 on the raw vectors (TEXMEX ground truth, ann-benchmarks) |
