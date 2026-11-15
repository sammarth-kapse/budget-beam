# Budget Beam: evaluation protocol (true, not inflated)

Standing rules for every experiment, table, results doc and Claude Code task.
Goal: know what the results really are, where a benchmark could flatter us, and
where we are weaker. Same text in the repo (`docs/EVAL.md`) and in the Claude
project (`claude/budget-beam-eval-protocol.md`). Written Nov 14, 2026.

## Headline rules

1. The headline number is the time speedup at exactly equal mean recall (the
   `pareto` view), on a quiet machine, with the default configuration, with its
   confidence interval.
2. The baseline is the fastest plain search available at that recall: our
   fixed ef or the library's own search, whichever is faster.
3. Beside every headline: the speedup over the best other stopping rule (our
   re-implementation or the authors' code, whichever is stronger), paired, with
   its interval. Overlapping intervals are reported as a tie.
4. No per-graph or per-dataset tuning in the headline. Tuned variants (cap,
   grid, new model) are separate, labelled rows.
5. Exhaustive: every policy, target, metric, graph and dataset is kept. Rows
   where we lose stay. `matched` False rows are flagged, not removed.
6. Counted work (distances, expansions or reads, model calls) and time are
   both reported. Modelled numbers (disk) are labelled "modelled".
7. Every number traces to a record in `results/`. Numbers from a non-quiet
   machine are labelled provisional.
8. Every results doc ends with a "where we are weaker" section.

## Views every result set must have

| View | What is reported | Why |
| --- | --- | --- |
| Equal mean recall | Time, distances, expansions at recall 0.90, 0.92, 0.95, 0.97, 0.98, 0.99 | The full curve; gains shrink at low targets |
| Equal tail recall | Speedup when policies are matched on the share of queries below 0.8 recall, and on 5th-percentile recall | DARTH aims at per-query recall; matching means can hide a worse tail |
| Recall distribution | Share below 0.8, share below target, 1st / 5th / 10th percentile recall | Same reason |
| Latency distribution | Mean, p50, p95, p99, p99.9 | Adaptive rules have a longer tail than fixed ef |
| Oracle | Share of the oracle's saving that each policy captures | Shows the ceiling, and when the ceiling itself is low |
| Overhead | Model calls per query; time spent in features and model | Savings in distances must survive the overhead |
| Cost of the method | Training queries needed; ground truth, tracing and training time; model size | Fixed ef needs none of this |
| Load | Latency including queue wait against offered load; capacity at saturation | Service time alone hides queueing |
| k | k = 1, 10, 100 (default 10) | Not yet run |
| Scale, dataset, graph | 250K / 500K / 1M; MS MARCO and GIST1M; HNSW, NSG, Vamana | One setting proves little |
| Authors' code | Official DARTH and LAET against their own plain HNSW | Our re-implementations might be weak |

## Ways a number gets inflated, and the guard

| Risk | Guard |
| --- | --- |
| The baseline sits at higher recall than ours. Seen on Vamana at 95%: 1.39x in the calibrated view, 1.16x at equal recall | Headline from the equal-recall view only; the calibrated view prints both recalls |
| Coarse knob ladder: a straight line between far-apart knobs overstates the work needed at the target. Seen: fixed ef bracket 65 to 97 at 0.97 on Vamana | Every policy and reference has ladder points within 0.3 recall points on each side of every target, measured on half B; fixed ef uses every integer ef in that window; bracket widths are printed in the pareto and disk tables, and a wider bracket fails the step |
| Weak baseline kernel | Library reference rows (hnswlib and Faiss HNSW on HNSW, Faiss NSG on NSG), timed in the same passes; in the pareto view they are read at exactly the target, and time speedups are against the fastest plain search there. Vamana has none: a stated limitation |
| Weak re-implementation of a competitor | The authors' code is run too; the stronger of the two is the bar |
| Competitors tuned less than ours | Same training queries, same model budget, same knob density (patience's knob is continuous); `one_shot` runs a plain search after its prediction, at any list size; official code run with the authors' recommended settings |
| Leakage between training, calibration and reporting queries | The three sets are compared by content at every bundle load; a bundle that shares a vector is refused, the check is in every record, and a test asserts the check works; ground truth is exact |
| Knobs picked using the reporting queries | Allowed only if every policy gets the same treatment, and said so; the calibrated view shows the drift from calibration half to reporting half |
| Defaults chosen while looking at MS MARCO HNSW results | New graphs and datasets run with frozen defaults |
| Overhead left out of the time | Timed service time includes features and model; `live_matches_replay` is True |
| Timing order, thermal drift, background load | 5 passes; the run order rotates every pass; references in the same passes; intervals resample passes as well as queries; per-pass means and their spread are recorded; quiet machine |
| Closed-loop load test hides queueing | Open-loop arrivals; latency includes queue wait |
| Load comparison at unequal recall | Budget Beam's price is lowered from its half-A knob until its recall on the served requests is at least fixed ef's at every load level |
| A record that cannot be traced to its code | Every record stores the resolved config, the commit, a dirty flag and the chip; a dirty tree prints a warning |
| Tail metrics from few queries (2,500 test queries: p99 is 25 queries) | Intervals on tail metrics; a larger test set if they are too wide |
| Milliseconds compared across codebases | Only ratios within one codebase; distance counts compared directly |
| Disk numbers are modelled | Labelled; assumptions listed (no cache, no overlapped reads, exact distances for steering) |
| Ties at the k-th neighbour counted as misses or hits inconsistently | One documented rule for all policies |

## Where we are weaker (known on Nov 14; keep current)

- GIST1M (HNSW, provisional): only 1.06x / 1.05x in time at equal recall (1.15x / 1.13x in distances). Ours captures about a quarter of the oracle's saving there, against more than half on MS MARCO. At 97% it is a tie with the DARTH-style rule.
- Time speedup is always below the distance speedup: each distance costs us about 7% more than it costs fixed ef (cause not yet known).
- p99 latency is 1.4x to 2.1x fixed ef's on NSG and Vamana (provisional). The mid-term claim is within 1.5x.
- Vamana at 95% recall: a tie with one-shot (1.16x vs 1.10x in memory, 1.28x vs 1.24x modelled disk). The oracle itself saves only 1.41x there.
- The DARTH-style rule has the fewest queries below 0.8 recall; ours has more queries just under the target than fixed ef.
- About half of the oracle's saving is still uncaptured.
- Needs labelled training queries, and ground truth to set the price lambda.
- No library reference for Vamana on macOS. Disk results are modelled, not measured.
- So far one dataset, one embedding model, one machine (Apple Silicon).
- Placing near-target ladder points, and matching recall under load, use half B (stated in the code and `docs/DECISIONS.md` rows 24 and 29). In `loaded` this can only add work to Budget Beam.
- Faiss rows are timed per whole pass, so their intervals vary with the drawn passes and the recall at each point, not with each query's time.
- Fixed ef's every-integer window gives it many more points near a target than the other rules. Its frontier then takes the cheapest of more noisy times, which can only favour fixed ef.
- The dense ladders make `pareto` slow: about 3 hours on GIST1M, mostly fixed ef's 179 integer list sizes (estimated from the committed curves).
- Still missing: a paired interval for Budget Beam against the best other rule (rule 3).

## Open audit questions (task A1 answers each from the code)

1. Are training, calibration (half A) and reporting (half B) queries disjoint on every dataset, and is that asserted anywhere?
2. For each step (`offline`, `timed`, `pareto`, `disk`, `loaded`): which queries choose the knob and which queries are reported?
3. How does `pareto` interpolate, in which coordinates, and how wide is the bracket around each target for every policy on every graph?
4. Does timed service time include feature computation and model inference for every policy?
5. Are policies interleaved in timing runs, how many repeats, which statistic is reported?
6. Is the load generator open-loop, and does reported latency include queue wait? How is capacity defined?
7. How are confidence intervals computed (paired, over queries, over runs)? Is there a paired interval for ours against the best other policy?
8. Do `one_shot`, `recall_target` and `patience` get the same training data, model budget and knob density as Budget Beam? Any setting that handicaps them?
9. How does recall treat exact distance ties at rank k?
10. Do all policies share the same graph, entry point and distance kernel, and the same compiler flags as the reference rows?
11. Which defaults were chosen by looking at test results, and on which data?
12. Anything else that could make Budget Beam look better or worse than it is.

## For every Claude Code task

- Read this file first.
- Never drop or filter rows; never retune the default configuration; a new variant gets its own name and its own results folder.
- End the summary with "Evaluation impact": whether the change could inflate or deflate any result, and which cached or committed results it invalidates.
