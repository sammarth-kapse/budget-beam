# Scope

## The problem

A graph index (HNSW, NSG, Vamana) has one search knob, the list size `ef`.
A server sets it once, high enough for the hard queries, and every query pays
for it. Per-query effort is very uneven: in the pilot, 45% of queries were
already exact at `ef = 16` and the hardest 10% used 57% of all work.

## What Budget Beam is

1. **Objective.** Minimize total search work subject to a target *mean* recall.
   This is an allocation problem across queries, not a per-query target.
2. **Mechanism.** The search pauses at checkpoints. A small tree model predicts
   the recall gained by searching further; the search continues only while
   predicted gain per unit of extra work is at least a shared price `lambda`.
   One price for all queries is the Lagrangian form of the allocation problem.
3. **System.** `lambda` is a single server-wide knob. Calibrated offline it hits a
   recall target; raised under load it sheds work from the queries that benefit
   least, so recall degrades smoothly while latency stays bounded.

## How it differs from the closest work

| Work | What it does | What it leaves open |
| --- | --- | --- |
| LAET (SIGMOD 2020) | One prediction per query of how far to search | No later correction; per-query view |
| DARTH (SIGMOD 2026) | Tree model predicts current recall during the search, 11 features, adaptive check intervals; stops at a per-query recall target | Per-query targets, not an aggregate budget. About 0.03 ms per prediction. Weaker on out-of-distribution queries. Not studied under load |
| Ada-ef (SIGMOD 2026) | Picks `ef` per query at run time from a statistical model of the query's distances, aiming at a declared recall target | A per-query target, not an aggregate budget |
| QBAT (PVLDB 2026) | "Performance mode" has our objective (least total work for a mean recall) and solves it exactly offline with dynamic programming; at run time a model predicts each query's budget once | Built for clustering indexes. On graphs the paper reports only preliminary results with a large gap to its oracle, and names better graph features and finer budgets as open. No study of concurrent serving |

So the gap we target: **the aggregate-budget objective, decided inside a graph
search with live signals, evaluated on a real server under load.**

## Claims to establish (each needs a result record)

| ID | Claim | Experiment step |
| --- | --- | --- |
| C1 | At matched mean recall (within 0.5 points), Budget Beam needs less service time than the best fixed `ef`, where fixed `ef` is tuned on a fine grid and runs as fast as hnswlib | `timed` |
| C2 | It beats one-shot (LAET-style) and recall-target (DARTH-style) rules on the same kernel | `offline`, `timed` |
| C3 | Under open-loop load near capacity, mean and p99 latency stay below the fixed-`ef` server's at the same recall | `loaded` |
| C4 | Raising the price with queue length keeps latency bounded past capacity, at a measured recall cost | `loaded` with `load_gain` |
| C5 | The saving in node expansions (SSD reads on a disk index) is larger than the saving in distance computations | `offline` |
| C6 | The gap to the oracle allocation quantifies what better prediction could still buy | `offline` (oracle row) |
| C7 | Results hold on a second, larger dataset (MS MARCO 1M) | all steps |

## What is deliberately out of scope

- Building better graphs, filtered search, updates, distributed serving.
- Quantized distances and a real disk index: stretch goals, after C1 to C7.
- Beating DARTH's official implementation on its own datasets: we compare
  stopping rules on one shared kernel and say so. Running official code is a
  stretch goal.

## Risks we already know

- **Model cost.** On a fast kernel a query takes tens of microseconds, so each
  prediction must cost well under one. The pilot's 200-tree model turned a
  counted saving into a timed loss in our rehearsal; a 30-tree model did not.
  See `docs/DESIGN.md`.
- **Scale.** At 200K vectors there is little time to save per query. The gain
  should grow with corpus size; C7 tests that.
- **Recall matching.** Speedups at unequal recall are meaningless. Records
  carry `recall_gap_vs_fixed` and a `matched` flag.

## Sources

- LAET: https://www.pdl.cmu.edu/ftp/BigLearning/mod0246-liA.pdf
- DARTH: https://arxiv.org/abs/2505.19001
- Ada-ef: https://arxiv.org/abs/2512.06636
- QBAT: https://www.vldb.org/pvldb/vol19/p3091-chockchowwat.pdf
