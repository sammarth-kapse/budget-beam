# Report figures and tables (task W1)

Rebuild (reads only committed records under `results/`; F1 also reads the msmarco1m caches in `$BUDGET_BEAM_DATA`):

```bash
make figs
# = PYTHONHASHSEED=0 PYTHONPATH=python ./.venv/bin/python -m scripts.figs.all (the seed keeps the PDFs byte-identical)
```

One script per figure or table in `scripts/figs/` (shared code in `common.py`, `pairs.py`, style `bb.mplstyle`); each runs alone too (`PYTHONPATH=python ./.venv/bin/python -m scripts.figs.f3_speedup`). A missing record, one with `git_dirty` true, or one git sees as uncommitted stops the script. Every printed number is in `numbers.json` with its record, field, `git_sha` and `committed_in` (derived values name every input); `tests/test_figs.py` resolves each one. `CHECKS.md` compares the numbers the text quotes with the records.

Outputs: `figs/<ID>.pdf` and `.png` (200 dpi), slide versions `slides/<ID>.png` (16:9), `tables/<ID>.md` and `.tex`, captions in `captions.md`.

| ID | kind | made from | files |
| --- | --- | --- | --- |
| F1 | figure (illustration, not a record) | cached traces of msmarco1m (illustration, not a record) | `figs/F1.pdf`, `figs/F1.png` |
| F2 | figure | results/<exp>/diagnose/stops_0.95_budget_beam.json | `figs/F2.pdf`, `figs/F2.png`, `slides/F2.png` |
| F3 | figure | results/<exp>/pareto/<t>_<policy>.json | `figs/F3.pdf`, `figs/F3.png`, `slides/F3.png` |
| F4 | figure | results/<exp>/pareto/vs_rule_<t>_seconds.json; results/<exp>/tuned/caps_timed/v1_vs_one_shot_{chosen,best}_<t>_seconds.json; results/<exp>/tuned/best/v1_vs_one_shot_best_<t>_ndist.json | `figs/F4.pdf`, `figs/F4.png`, `slides/F4.png` |
| F5 | figure | results/<exp>/baselines/<row>_<t>.json; results/<exp>/pareto/<t>_budget_beam.json, curves.csv | `figs/F5.pdf`, `figs/F5.png` |
| F6 | figure | results/<exp>/pareto/, tuned/pareto/, tuned/caps_timed/ <t>_<row>.json (svc_ms_p50/p95/p99_at_target) | `figs/F6.pdf`, `figs/F6.png` |
| F7 | figure | results/<exp>/loaded/<load>_<policy>.json; results/{msmarco1m,gist1m}/realload/run.json | `figs/F7.pdf`, `figs/F7.png`, `slides/F7.png` |
| F8 | figure | results/<exp>/pareto/<t>_{budget_beam,one_shot}.json; diagnose/rules_<t>_bb_true_gain.json; ablate/{bb_exact,bb_done}/<t>.json | `figs/F8.pdf`, `figs/F8.png`, `slides/F8.png` |
| F9 | figure | results/<exp>/variants/<e>/<t>.json; results/<exp>/ablate/<row>/<t>.json (vs_v1) | `figs/F9.pdf`, `figs/F9.png` |
| F10 | figure | results/{msmarco1m,gist1m}/overhead/<t>_all_<part>.json | `figs/F10.pdf`, `figs/F10.png`, `slides/F10.png` |
| F11 | figure | results/msmarco1m_vamana_ssd/pareto/, disk_check/; results/msmarco1m_vamana/disk/ | `figs/F11.pdf`, `figs/F11.png`, `slides/F11.png` |
| T0 | table | docs/SCOPE.md | `tables/T0.md`, `tables/T0.tex` |
| T1 | table | every record of each step | `tables/T1.md`, `tables/T1.tex` |
| T2 | table | results/msmarco1m/timed/, pareto/ | `tables/T2.md`, `tables/T2.tex` |
| T3 | table | results/<exp>/pareto/<t>_budget_beam.json, vs_rule_<t>_seconds.json | `tables/T3.md`, `tables/T3.tex` |
| T4 | table | results/<exp>/baselines/; results/gist1m_faissgraph/counted/ | `tables/T4.md`, `tables/T4.tex` |
| T5 | table | results/<exp>/tuned/pairs/pareto/, tuned/caps_timed/, tuned/best/ | `tables/T5.md`, `tables/T5.tex` |
| T6 | table | results/<exp>/cost/method.json, timed/, ablate/n*/ | `tables/T6.md`, `tables/T6.tex` |
| T7 | table | results/<exp>/variants/, ablate/ | `tables/T7.md`, `tables/T7.tex` |
| T8 | table | docs/PLAN.md phase 5; the records named | `tables/T8.md`, `tables/T8.tex` |
| T9 | table | results/<exp>/disk/ | `tables/T9.md`, `tables/T9.tex` |
| T9b | table | results/msmarco1m_vamana_ssd/ | `tables/T9b.md`, `tables/T9b.tex` |
| T10 | table | results/{msmarco250k,msmarco500k,msmarco1m}/pareto/ | `tables/T10.md`, `tables/T10.tex` |
| T11 | table | results/<exp>{_k1,,_k100}/pareto/, censored/ | `tables/T11.md`, `tables/T11.tex` |
| T12 | table | results/<exp>/holdout/<name>/ | `tables/T12.md`, `tables/T12.tex` |
| T13 | table | results/{msmarco1m,gist1m}/realload/run.json | `tables/T13.md`, `tables/T13.tex` |
| T14 | table | results/{msmarco1m,msmarco1m_bgebase}{,_nsg,_vamana}/pareto/, tuned/caps_timed/ | `tables/T14.md`, `tables/T14.tex` |

## Captions

**F1.** Illustration, not a record: test query #150 on MS MARCO 1M (HNSW) at the rules' knobs for 0.95 mean recall, chosen by a rule fixed beforehand (the median distance saving over fixed ef among queries where both reach the same recall). Top: recall@10 against distances as a plain search's list grows, with where each rule stops. Bottom: Budget Beam's predicted recall gain per extra distance at each checkpoint (best horizon, the C++ policy's score) against its one price; it stops at the first checkpoint below the price. Replayed offline from cached traces; nothing timed.

**F2.** Where the distance-priced oracle stops at 0.95 mean recall: share of the calibration queries (half A, counted) whose oracle stop is at the first checkpoint (L = 16), at checkpoints 1 to 3 (L = 20 to 32), 4 to 8 (L = 40 to 96) and 9 to 18 (L = 128 to 1024). The `diagnose` records keep these four groups, not each checkpoint. On the three MS MARCO graphs most queries need nothing past the first checkpoint (0.59, 0.62, 0.83); on GIST1M the largest group needs checkpoint 9 or later (0.55).

**F3.** Time speedup over the fastest plain search at exactly equal mean recall, at 0.90 to 0.99, for Budget Beam and the three default stopping rules re-implemented on the same kernel (quiet run 3, `pareto`). Bars are 95% bootstrap intervals over passes and test queries; a hollow marker has no interval (the curve misses the target in more than 2.5% of draws); "out of range" marks a target the rule's knobs do not reach on the test queries.

**F4.** Budget Beam against each rival at exactly equal mean recall, paired, in time (rival's time over Budget Beam's: above 1 Budget Beam is faster), with 95% intervals. Filled: the best default rule at that target (quiet run 3). Hollow circle: one-shot at the cap chosen per target on the calibration queries (tuned, quiet runs 7 and 8). Hollow diamond: the best one-shot found among 208 candidates on the calibration queries (tuned, quiet runs 7 and 8); grey diamonds marked "counted" are counted distances where that rule uses another grid and was not timed. Each pair comes from its own run. Text at the right of a row says why a marker is missing.

**F5.** The authors' code at the mean recall each of its rows reached on the test queries (declared targets 0.90 to 0.99): its distances (top) and time (bottom) over the authors' own plain HNSW at that recall, within their codebase (quiet runs 4 and 6). Filled squares: the authors' setting (efSearch 500); hollow squares: efSearch 1024, not the authors' setting. Orange: Budget Beam over our fixed ef at the six targets, within our codebase (quiet run 3); vertical lines: the highest mean recall our Budget Beam and fixed ef curves reach. A row that reached no recall is not drawn (laet at 0.97 on GIST1M: no multiplier reached the validation criterion; laet at 0.98 on GIST1M: no multiplier reached the validation criterion; laet at 0.99 on GIST1M: no multiplier reached the validation criterion; laet at 0.99 on HNSW: no multiplier reached the validation criterion; laet_ef1024 at 0.98 on GIST1M: no multiplier reached the validation criterion; laet_ef1024 at 0.99 on GIST1M: no multiplier reached the validation criterion); refused: DARTH, efSearch 1024 on GIST1M (needs about 14.7 GiB, above the budget of 13.00 GiB (physical memory minus 3 GiB)).

**F6.** Service time at exactly 0.95 and 0.97 mean recall on the test queries: median (circle), 95th (square) and 99th percentile (triangle), single thread, no queueing. Each group is one quiet-machine run, with fixed ef and Budget Beam timed in the same passes as the rival; milliseconds compare only within a group. Tuned rows (one-shot with cap 256; one-shot at the cap chosen per target on the calibration queries) are hollow. Percentiles have no intervals. Budget Beam's p99 is above fixed ef's in 24 of 24 groups (same run, same target).

**F7.** Latency under load, queue wait included. (a) Recorded load runs (quiet run 2, target 0.97, 7 workers, open loop, 3 seeds): mean (dashed) and p99 (solid) against offered load as a share of fixed ef's capacity; Budget Beam's price is lowered until its recall on the served requests is at least fixed ef's. (b) Real-load records (this laptop, engine only, quiet machine, Nov 21; DECISIONS 70): p99 of every open-loop run against load, one point per repeat, the line through the median of the repeats; a red ring marks a run the record flags as overloaded. Inset: capacity with all requests released at once (median of 3 repeats); load control searches less when the queue is long, so its capacity is not a capacity at equal recall ("not comparable"). GIST1M: one-shot, per-target cap (tuned) not run (skipped: no one_shot knob reaches fixed ef's recall on the served requests). (a) and (b) are separate runs and never share an axis.

**F8.** Share of the oracle's saving over fixed ef that each rule captures, in counted distances, at 0.95 and 0.97 mean recall: (fixed - rule) / (fixed - oracle). Budget Beam and one-shot are read on the test queries (quiet run 3, 95% intervals). The other three are read on the calibration queries (half A), point estimates for the true-gain rule: Budget Beam's rule given the true future gain instead of its prediction (`diagnose`), and two bounds that see the query's true recall and stop it once it is exact or finished (IMP-A, labelled "bound"; never results).

**F9.** What each part of Budget Beam is worth, offline on the calibration queries (half A), in counted distances: v1's distances over the row's at exactly the target, paired, 95% intervals (above 1: the change needs fewer distances than v1). (a) The five V2a changes (E1 to E5). (b) The E8 ablations, v1 with one thing changed, at 0.95 (filled) and 0.97 (hollow). One seed except the seed rows; nothing timed; never a headline. × marks a row out of range at that target.

**F10.** Budget Beam's time per distance over a plain search's on the same work (every query ends at Budget Beam's stop list size with the same distances and top-k, checked), split into resuming the search at each checkpoint, computing the features and calling the model (paired differences of arms timed in the same passes; quiet run 8, test queries, at the committed `timed` knobs). The black marker is the whole difference with its 95% interval: HNSW 1.06x [1.06, 1.06] at 0.95; HNSW 1.06x [1.06, 1.06] at 0.97; GIST1M 1.03x [1.03, 1.03] at 0.95; GIST1M 1.03x [1.03, 1.03] at 0.97.

**F11.** Real SSD reads on MS MARCO 1M with the Vamana graph (quiet machine, Nov 22). (a) Time speedup over fixed ef at exactly equal mean recall with every expanded node read from the SSD, uncached, one read at a time (filled, 95% intervals), beside the modelled disk speedup of the same graph (hollow; CPU time plus reads times one measured 4 KB read, quiet run 3). (b) Measured time over modelled time for each rule and target (point estimates of two runs, not paired). Distances come from vectors in RAM, not compressed codes, so this is not a DiskANN reproduction. Budget Beam is out of range at 0.90 (not drawn).

**T0.** Closest work and what it leaves open (docs/SCOPE.md).

**T1.** Setup. Every quiet run on one Apple M1 Pro laptop (16 GB), single thread unless loaded; per run, the steps, the commit the records were made at and the commits they were committed in, read from the records themselves. "counted" steps time nothing.

**T2.** MS MARCO 1M (HNSW) read two ways. Calibrated view (`timed`, quiet run 2): each rule at the knob set on the calibration queries, so its recall on the test queries differs from fixed ef's by the gap shown; speedup over our fixed ef. Equal-recall view (`pareto`, quiet run 3, another night): every curve read at exactly the target, speedup over the fastest plain search. The headline uses the equal-recall view; the calibrated view is higher where a rule's recall sits below fixed ef's.

**T3.** Headline (quiet run 3, `pareto`, test queries): Budget Beam's time speedup over the fastest plain search at exactly equal mean recall, 95% intervals; below each, its paired time ratio over the best default rule at that target and the verdict.

**T4.** The authors' code (quiet runs 4 and 6, test queries). (b) Each row over the authors' own plain HNSW at exactly the mean recall it reached, in distances and in time (against the faster of their plain searches), within their codebase. (c) Distances per query. (a) On GIST1M only, on the authors' own graph imported read-only (task G, counted): their distances over our fixed ef's and Budget Beam's at the same recall ("beyond our curves" where ours does not reach it). efSearch 1024 rows are not the authors' setting. Then Budget Beam on their graph.

**T5.** Budget Beam against tuned one-shot rows (rival's time / Budget Beam's, paired within each run; above 1 Budget Beam is faster). Cap 256: quiet run 5. Per-target cap and best one-shot found: quiet runs 7 and 8; "counted" cells are distances where the best rule uses another grid and was not timed. Over the 21 cells where the best default rule has a pair (0.90 to 0.99): 14 wins, 2 marginal wins, 3 ties, 0 losses, 2 unknown over 21. Against the strongest rival found at each graph and target (the lowest point estimate among the best default rule, the per-target cap and the best one-shot, each paired in its own run), over 22 cells: 3 wins, 1 marginal win, 12 ties, 3 losses, 3 unknown over 22.

**T6.** Cost of the method (quiet run 2, this machine): ground truth, traces and training in wall-clock seconds and the gain model's size; model calls per query and the share of service time in features and policy at 0.95 / 0.97 (instrumented pass); and, on the calibration queries in counted distances, Budget Beam fitted on the first N training queries against v1 (20,000), paired (above 1: fewer distances than v1).

**T7.** The five V2a changes and the E8 ablations against v1, on the calibration queries (half A), counted distances, paired: v1's distances over the row's (above 1: the row needs fewer distances). One seed except the seed rows; nothing timed. Intervals are rounded to two decimals; a loss whose upper end is shown as 1.00 has an upper end just below 1.

**T8.** Promised at the mid-term and delivered, with the records that show it.

**T9.** Modelled disk (quiet run 3): time per query modelled as measured CPU time plus node reads times one measured uncached 4 KB read, no cache and no overlapped reads; Budget Beam's modelled speedup and read saving over fixed ef at exactly equal mean recall, and its paired ratio over the best other rule in modelled time. Labelled modelled throughout.

**T9b.** Real SSD reads on MS MARCO 1M with the Vamana graph (quiet machine, Nov 22): every expanded node read from the SSD, uncached, one at a time; distances from vectors in RAM, so not a DiskANN reproduction. Budget Beam over fixed ef in time at exactly equal mean recall; paired over the best other rule; paired over one-shot at the cap chosen per target on the calibration queries (tuned_caps_timed, another run); measured over modelled time (disk_check, point estimates of two runs). Milliseconds compare only within one run.

**T10.** Corpus size on MS MARCO with HNSW: nested 250K and 500K subsets of the 1M corpus with the same queries (quiet run 6) and the 1M record (quiet run 3, another night, so not paired with the others). Budget Beam's time speedup over the fastest plain search at exactly equal mean recall, and its paired ratio over the best other rule.

**T11.** k = 1, 10 and 100 on the HNSW graphs (the k = 10 graph searched at each k; k = 1 and 100 in quiet run 7, k = 10 in quiet run 3). Budget Beam's time speedup over the fastest plain search at exactly equal mean recall; its paired ratio over the best other rule; and the share of training queries whose one-shot need label is censored (no perfect recall@k within L = 1024), which may weaken one-shot at k = 100.

**T12.** Queries no step had seen (10,000 fresh MS MARCO queries; GIST1M's 999 official queries), counted, read once with the graph, models, calibration knobs and tuned rules frozen: Budget Beam's distances saving over each rival at exactly the target, paired; in brackets the test queries' value the record copies, where there is one.

**T13.** Real-load records (this laptop, engine only, quiet machine, Nov 21; target 0.97). Capacity with all requests released at once, median of 3 repeats, and over fixed ef's; load control searches less when the queue is long, so its capacity is not comparable. p99 latency at light load (0.5 of fixed ef's capacity, open loop), one value per repeat: the tuned one-shot's p99 is below Budget Beam's on MS MARCO there.

**T14.** MS MARCO 1M with two embedding models, bge-small (384-d) and bge-base (768-d), on the HNSW, NSG and Vamana graphs, test queries. Time and distance speedups of Budget Beam at exactly equal mean recall from `pareto` (bge-small: quiet run 3; bge-base: EB quiet runs 1 (NSG, Vamana) and 2 (HNSW)), 95% intervals; time over the fastest plain search (named in parentheses), distances over fixed ef. Class of the bge-base time cell against bge-small's interval (reading rule, section 1): larger if its lower end is above bge-small's upper end; holds if its lower end is above 1 and its upper end above bge-small's lower end; smaller if its lower end is above 1 and its upper end at or below bge-small's lower end; gone if the interval holds 1 or the target is out of range; reversed if its upper end is at or below 1 (on a boundary the less favourable class). Default-rule tally over the six targets 0.90 to 0.99: the verdict of Budget Beam's paired time ratio over the best default rule (`pareto/vs_rule_<t>_seconds`); marginal: a win whose lower end rounds to 1.00; out of range: Budget Beam, or every other rule, has no cost at the target. Tuned one-shot tally over the same cells (`tuned_caps_timed --best`; bge-small: quiet runs 7 and 8; bge-base: EB quiet run 3): per cell the lower point estimate of Budget Beam's paired time ratio over one-shot at its per-target cap and over the best one-shot found, or the one record with a ratio; not timed: the chosen cap or rule was not timed; unreached: no candidate reaches the target on the calibration queries. Last column: the cells of that tally where the rival is faster (upper end below 1). bge-base (BAAI/bge-base-en-v1.5, 768-d): same passages and queries as bge-small row for row, default configuration unchanged, nothing tuned for the new data; separate runs, not paired; bge-base HNSW checks plain search against Faiss HNSW only (DECISIONS 72); bge-large not run.

