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

| View | What is reported | Why | Where (records) |
| --- | --- | --- | --- |
| Equal mean recall | Time, distances, expansions at recall 0.90, 0.92, 0.95, 0.97, 0.98, 0.99 | The full curve; gains shrink at low targets | `pareto`, `disk`; a target no knob of a policy reaches is marked out of range |
| Best other rule | Budget Beam over the cheapest other stopping rule at each target, in time, distances and expansions (disk: modelled time, CPU time, reads), paired, "tie" when the interval holds 1 | Rule 3 | `pareto/vs_rule_*`, `disk/vs_rule_*` |
| Equal tail recall | Speedup when policies are matched on the share of queries below 0.8 recall, and on 5th-percentile recall | DARTH aims at per-query recall; matching means can hide a worse tail | `pareto/tail_*` |
| Recall distribution | Share below 0.8, share below target, 1st / 5th / 10th percentile recall | Same reason | `offline`, `timed`; `pareto` at the target |
| Latency distribution | Mean, p50, p95, p99, p99.9 | Adaptive rules have a longer tail than fixed ef | `timed`; `pareto` at the target |
| Oracle | Share of the oracle's saving that each policy captures, against an oracle priced in the same unit (distances, expansions, reads) | Shows the ceiling, and when the ceiling itself is low | `pareto` (`oracle_share_dist`, `_exp`), `disk` (`oracle_share_reads`); two oracle rows in `offline` |
| Overhead | Model calls per query; time spent in features and model | Savings in distances must survive the overhead | `timed` (one instrumented pass per run); model calls also in `offline` and `pareto` |
| Cost of the method | Training queries needed; ground truth, tracing and training time; model size | Fixed ef needs none of this, apart from ground truth on its calibration queries | `cost` step |
| Load | Latency including queue wait against offered load; capacity at saturation | Service time alone hides queueing | `loaded` |
| k | k = 1, 10, 100 (default 10) | Not yet run | |
| Scale, dataset, graph | 250K / 500K / 1M; MS MARCO and GIST1M; HNSW, NSG, Vamana | One setting proves little | configs |
| Authors' code | Official DARTH and LAET against their own plain HNSW | Our re-implementations might be weak | Not yet run |

## Ways a number gets inflated, and the guard

| Risk | Guard |
| --- | --- |
| The baseline sits at higher recall than ours. Seen on Vamana at 95%: 1.39x in the calibrated view, 1.16x at equal recall | Headline from the equal-recall view only; the calibrated view prints both recalls |
| Coarse knob ladder: a straight line between far-apart knobs overstates the work needed at the target. Seen: fixed ef bracket 65 to 97 at 0.97 on Vamana | Every policy and reference has ladder points within 0.3 recall points on each side of every target it can reach, measured on half B; fixed ef uses every integer ef in that window; bracket widths are printed in the pareto and disk tables, and a wider bracket fails the step. A target outside a policy's knob range is printed "out of range" and gets no cost; a target between two candidate knobs that are already more than 0.3 points apart is printed with its width and "(knob)" |
| Weak baseline kernel | Library reference rows (hnswlib and Faiss HNSW on HNSW, Faiss NSG on NSG), timed in the same passes; in the pareto view they are read at exactly the target, and time speedups are against the fastest plain search there. Vamana has none: a stated limitation |
| Weak re-implementation of a competitor | The authors' code is run too; the stronger of the two is the bar |
| Competitors tuned less than ours | Same training queries, same model budget, same knob density (patience's knob is continuous); `one_shot` runs a plain search after its prediction, at any list size; official code run with the authors' recommended settings |
| Leakage between training, calibration and reporting queries | The three sets are compared by content at every bundle load; a bundle that shares a vector is refused, the check is in every record, and a test asserts the check works; ground truth is exact |
| Knobs picked using the reporting queries | Allowed only if every policy gets the same treatment, and said so; the calibrated view shows the drift from calibration half to reporting half |
| Defaults chosen while looking at MS MARCO HNSW results | New graphs and datasets run with frozen defaults |
| Overhead left out of the time | Timed service time includes features and model; `live_matches_replay` is True; the overhead split comes from a separate instrumented pass, so no clock runs inside the timed loop |
| Timing order, thermal drift, background load | 5 passes; the run order rotates every pass; references in the same passes; intervals resample passes as well as queries; per-pass means and their spread are recorded; quiet machine |
| Closed-loop load test hides queueing | Open-loop arrivals; latency includes queue wait |
| Load comparison at unequal recall | Budget Beam's price is lowered from its half-A knob until its recall on the served requests is at least fixed ef's at every load level |
| A record that cannot be traced to its code | Every record stores the resolved config, the commit, a dirty flag and the chip; a dirty tree prints a warning |
| Tail metrics from few queries (2,500 test queries: p99 is 25 queries, p99.9 is 3) | Equal-tail speedups have intervals; latency and recall percentiles do not yet; a larger test set if they are too wide |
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
- Six curve targets make `pareto` and `disk` slower still: near 0.98 and 0.99 fixed ef's curve is flat, so the 0.3-point windows hold hundreds of integer list sizes at deep searches. Planned offline from the Nov 14 caches, fixed ef's ladder has 700 points on MS MARCO HNSW, 588 on NSG, 413 on GIST1M and 279 on Vamana. From committed per-distance times, kernel passes alone take about 6 h (GIST1M), 4 h (NSG) and 1.5 h (Vamana) per step, about 90% of it fixed ef. Not yet measured.
- Some targets are out of reach: on GIST1M a plain search at L = 1024 reaches 0.982 on half B, so 0.99 has no cost for anyone, and 0.98 sits at the very end of every curve. On Vamana the first checkpoint is already at 0.917, so the staged rules have no cost at 0.90 (Budget Beam has one at 0.92, the others do not). On NSG Budget Beam's most thorough knob (price 1e-7) reaches 0.98996, just short of 0.99, while the other rules reach 0.9901: Budget Beam has no cost there. That is a limit of its knob range, and it counts against us.
- On Vamana fixed ef cannot be placed within 0.3 points of 0.90 or 0.92: one integer ef moves recall by 0.44 and 0.33 points there. These brackets are printed as knob limits.
- The best other rule is chosen on the point estimate, then its ratio gets an interval; a different rival could be cheapest in some bootstrap draws.
- With k = 10 per-query recall moves in steps of 0.1, so the equal-tail view on 5th-percentile recall is coarse: the level is one of a few values, and costs between them are interpolated.
- The overhead split is measured on a slower, instrumented pass (one pass, after the timed ones); its shares, not its absolute times, are the numbers to quote.
- The cost of the method is wall-clock time on one machine; ground truth uses NumPy's BLAS on all cores.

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
