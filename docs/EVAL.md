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
| Authors' code | Official DARTH and LAET against their own plain HNSW at exactly equal recall (time and distance ratios within their codebase), with their distance counts beside ours | Our re-implementations might be weak | `baselines` (`docs/BASELINES.md`); smoke only, not yet run on gist1m or msmarco1m |

## Ways a number gets inflated, and the guard

| Risk | Guard |
| --- | --- |
| The baseline sits at higher recall than ours. Seen on Vamana at 95%: 1.39x in the calibrated view, 1.16x at equal recall | Headline from the equal-recall view only; the calibrated view prints both recalls |
| Coarse knob ladder: a straight line between far-apart knobs overstates the work needed at the target. Seen: fixed ef bracket 65 to 97 at 0.97 on Vamana | Every policy and reference has ladder points within 0.3 recall points on each side of every target it can reach, measured on half B; fixed ef and one_shot also get the next point out on each side (two list sizes per side); bracket widths are printed in the pareto and disk tables, and a wider bracket fails the step. A target outside a policy's knob range is printed "out of range" and gets no cost; a target between two candidate knobs that are already more than 0.3 points apart is printed with its width and "(knob)" |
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
| Bootstrap draws in which a curve misses the target are dropped, keeping only the resamples where it is easy (or hard) to reach. Seen: Budget Beam at 0.99 on NSG, 0.99x [1.09, 1.30] | Such draws count as unknown at both ends; above about 2.5% of draws there is no interval; every interval holds its estimate (a test checks every record); ladders reach 1 point past the end targets where the knobs allow (DECISIONS 45) |
| Ties at the k-th neighbour counted as misses or hits inconsistently | One documented rule for all policies |

## Where we are weaker (known on Nov 15; keep current)

- Every committed pareto and disk record (cedd3e7) has biased intervals at the end targets: 0.90 and 0.99 on MS MARCO HNSW and NSG, 0.90 and 0.98 on GIST1M, 0.92 and 0.99 on Vamana, and some equal-tail rows at 0.92 (GIST also at 0.95 and 0.97). Draws that missed the target were dropped (DECISIONS 45). Point estimates are unaffected; the verdicts there ("win" at 0.90, "tie" or "loss" at 0.98 to 0.99) are not supported until pareto and disk are rerun. 0.99 on NSG, 0.98 on GIST1M and 0.92 on Vamana sit at the end of the knob ranges and will have no interval at all.
- Where the gap to the oracle comes from: `docs/DIAGNOSIS.md` (task M0, half A only).
- The authors' DARTH and LAET (`baselines` step) have not run on real data yet, so rule 3's "stronger of the two" is still our re-implementation everywhere. Their code runs on its own Faiss graph and kernel, compares only with its own plain HNSW, has no per-query times and no expansion counts, and stops at efSearch 500; the LAET there is the DARTH authors' port (`docs/BASELINES.md`).

- GIST1M (HNSW, provisional): only 1.06x / 1.05x in time at equal recall (1.15x / 1.13x in distances). Ours captures about a quarter of the oracle's saving there, against more than half on MS MARCO. At 97% it is a tie with the DARTH-style rule.
- Time speedup is always below the distance speedup: in every record so far each distance costs the staged rules about 7% more than it costs fixed ef. The cause was the pile (`docs/AUDIT.md` section T); task K1 (Nov 15, DECISIONS 44) made checkpoint work proportional to what changed and sped up the kernel without changing any distance, but no record has been made with it yet. Every timed number below is from the earlier kernel.
- p99 latency is 1.4x to 2.3x fixed ef's (quiet run below: 1.76x / 1.93x on HNSW, 1.76x / 2.33x on NSG, 1.42x / 2.01x on Vamana at 0.95 / 0.97; the earlier provisional runs gave 1.4x to 2.1x on NSG and Vamana). The mid-term claim is within 1.5x.
- MS MARCO 1M, quiet run (`results/msmarco1m*/timed`, run at 91680df, committed in 1bcb629; calibrated view, so recalls differ by up to 0.7 points):
  - Faiss HNSW is 1.3x faster than our fixed ef (1.32x at 0.95 and 1.27x at 0.97, at 0.7 and 0.4 points higher recall): 0.165 vs 0.232 us per distance at 0.95, 0.173 vs 0.235 at 0.97. On HNSW our fixed ef was not the fastest plain search, so time speedups have to be read against Faiss HNSW (the pareto view does this). This is the pre-K1 kernel; which plain search is fastest must be read again from new records.
  - The fair one_shot is close to Budget Beam in time: its service time is 9% / 13% above ours on HNSW, 16% / 0.4% on NSG and 6% / 5% on Vamana (0.95 / 0.97). On NSG at 0.97 it is a tie (1.70x vs 1.71x over fixed ef).
- Vamana at 95% recall: a tie with one-shot (1.16x vs 1.10x in memory, 1.28x vs 1.24x modelled disk). The oracle itself saves only 1.41x there.
- The DARTH-style rule has the fewest queries below 0.8 recall; ours has more queries just under the target than fixed ef.
- About half of the oracle's saving is still uncaptured.
- Needs labelled training queries, and ground truth to set the price lambda.
- No library reference for Vamana on macOS. Disk results are modelled, not measured.
- So far one dataset, one embedding model, one machine (Apple Silicon).
- Placing near-target ladder points, and matching recall under load, use half B (stated in the code and `docs/DECISIONS.md` rows 24 and 29). In `loaded` this can only add work to Budget Beam.
- Faiss rows are timed per whole pass, so their intervals vary with the drawn passes and the recall at each point, not with each query's time.
- Near each target fixed ef and one_shot get two ladder points on each side, the other rules and the library references one (DECISIONS 40). A frontier takes the cheapest of its noisy times, so more points can only favour fixed ef and one_shot. Before R1 (Nov 15) fixed ef ran at every integer ef in the 0.3-point window, which favoured it more.
- Run time of `pareto` and `disk`: with the every-integer window, fixed ef's ladder had 700 points on MS MARCO HNSW, 588 on NSG, 413 on GIST1M and 279 on Vamana (planned from the Nov 14 caches), and one step took hours. R1 keeps at most four near-target points per target for fixed ef, and `disk` reuses pareto's timings from the same commit and config (DECISIONS 41). Both steps print their planned points and an estimated run time; the new run times are not yet measured.
- Some targets are out of reach: on GIST1M a plain search at L = 1024 reaches 0.982 on half B, so 0.99 has no cost for anyone, and 0.98 sits at the very end of every curve. On Vamana the first checkpoint is already at 0.917, so the staged rules have no cost at 0.90 (Budget Beam has one at 0.92, the others do not). On NSG Budget Beam's most thorough knob (price 1e-7) reached 0.98996, just short of 0.99, while the other rules reach 0.9901: Budget Beam had no cost there. Its ladder now ends at price 0, which never stops early (DECISIONS 42), so its curve reaches the end of the grid; not yet rerun.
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
