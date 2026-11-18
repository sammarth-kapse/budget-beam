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
| k | k = 1 and 100 beside the default 10, on the two HNSW experiments: every policy, target and view of `offline` and `pareto` (optionally `timed`, `disk`, `cost`), on the k = 10 experiment's own graph (`graph_from`), with exact ground truth at that k; grids fixed before any result (k = 1: the default grid; k = 100: L = 100 then the default sizes above 100), every other setting the default | Gains can depend on k: k = 1 is the classic nearest-neighbour case, k = 100 a reranking one | `msmarco1m_k1`, `msmarco1m_k100`, `gist1m_k1`, `gist1m_k100` (DECISIONS 54): configured and tested on synthetic data, not yet run; the authors' code refuses k other than 10 (`docs/BASELINES.md`) |
| Scale, dataset, graph | 250K / 500K / 1M; MS MARCO and GIST1M; HNSW, NSG, Vamana | One setting proves little | configs |
| Authors' code | Official DARTH, DARTH+ and LAET against their own plain HNSW at exactly equal recall (time and distance ratios within their codebase), with their distance counts beside ours; at the authors' efSearch 500, and at efSearch 1024 in rows labelled "not the authors' setting" | Our re-implementations might be weak; at efSearch 500 their code has no bar at 0.97 to 0.99 on GIST1M | `baselines` (`docs/BASELINES.md`); DARTH and LAET at 500 run on msmarco1m and gist1m (quiet run 4); DARTH+ at 500 and DARTH, DARTH+ and LAET at efSearch 1024 (task B3) run in quiet run 6 (made at a00d639 on msmarco1m and c4642b1 on gist1m, committed in c4642b1 and 5bcb2c5); a row that does not fit in memory is recorded as refused with the memory it needs (DARTH at 1024 on gist1m: about 14.7 GiB against a 13 GiB budget); their code searches HNSW only |
| Tuned variants | grid10 and cap256 (and the one_shot rival under each change) beside every default row, at the six curve targets, paired against v1 and the best other rule, with p99 and p99.9 over fixed ef's; one_shot at the caps that tuned_caps chose on half A, timed beside fixed ef, v1, one_shot and one_shot_cap256 | Rule 4: tuned rows are separate and labelled | `tuned_pareto`, `tuned_disk` (`results/<exp>/tuned/pareto/`, `tuned/disk/`): quiet run 5 on all four experiments; v1 against one_shot_cap256, one_shot_grid10 and every rule at once (`v1_vs_*`), derived from quiet run 5's timings by `tuned_pairs` (`tuned/pairs/`), and the cap chosen per target on half A among 24 to 768 and none, counted, with `no_smaller_cap_reaches` in each choice record (`tuned_caps`, `tuned/caps/`, DECISIONS 52 and 56): `tuned_pairs` has records from Nov 16 on all four experiments, and `tuned_caps` was rerun after T1c on Nov 17 (made at 11b9c40, 72a4432, 10b2bc1 and 8052b5f, committed in 72a4432, 10b2bc1, 8052b5f and 0e92378); `tuned_caps_timed` (`tuned/caps_timed/`, DECISIONS 57, task T2) times one_shot at the caps given with `--caps`, each one_shot's chosen cap in a committed choice record, in the same passes as fixed ef, v1, one_shot and one_shot_cap256, and pairs v1 with each and with one_shot at each target's chosen cap (cost and p99 over v1's); to run on msmarco1m and msmarco1m_nsg with caps 48, 64 and 128, no records yet |
| Ablations | v1 with one thing changed per row (horizons, feature groups, training size, model size, checkpoint grid, recall floor, seeds) and one_shot under the same change, at the six curve targets in counted distances on half A, paired against v1, with the seed spread of one_shot over v1; v1 and one_shot reproduce the variants records, and the committed pareto half-B speedup is printed beside them, labelled. Task IMP-A (DECISIONS 58): bound rows that see the true recall (bb_exact, bb_done; labelled bound in every record, never a result), a per-query price from the need model with no refit (price_need_m50, price_need_p50), and the depth records (each rule's distances, recall and captured share by the oracle's stop at 0.95 and 0.97) | Shows which parts of the method carry the saving; offline only, never a headline (rule 4) | `ablate` (`results/<exp>/ablate/`, `docs/ABLATIONS.md`, DECISIONS 53): records from Nov 16 on all four experiments (half A, nothing timed), made at f9adb72 (msmarco1m), 2a6847e (msmarco1m_nsg), 6a234ee (msmarco1m_vamana) and 5e888ea (gist1m), committed in 2a6847e, 6a234ee, 5fc9350 and f9adb72; on each, v1 and one_shot equal the variants records at the 10 rows both read (`ablate/checks/variants_match.json`); `docs/ABLATIONS.md` has no results section yet |

## Ways a number gets inflated, and the guard

| Risk | Guard |
| --- | --- |
| The baseline sits at higher recall than ours. Seen on Vamana at 95%: 1.39x in the calibrated view, 1.16x at equal recall | Headline from the equal-recall view only; the calibrated view prints both recalls |
| Coarse knob ladder: a straight line between far-apart knobs overstates the work needed at the target. Seen: fixed ef bracket 65 to 97 at 0.97 on Vamana | Every policy and reference has ladder points within 0.3 recall points on each side of every target it can reach, measured on half B; fixed ef and one_shot also get the next point out on each side (two list sizes per side); bracket widths are printed in the pareto and disk tables, and a wider bracket fails the step. A target outside a policy's knob range is printed "out of range" and gets no cost; a target between two candidate knobs that are already more than 0.3 points apart is printed with its width and "(knob)" |
| Weak baseline kernel | Library reference rows (hnswlib and Faiss HNSW on HNSW, Faiss NSG on NSG), timed in the same passes; in the pareto view they are read at exactly the target, and time speedups are against the fastest plain search there. Vamana has none: a stated limitation |
| Weak re-implementation of a competitor | The authors' code is run too; the stronger of the two is the bar |
| Competitors tuned less than ours | Same training queries, same model budget, same knob density (patience's knob is continuous); `one_shot` runs a plain search after its prediction, at any list size; official code run with the authors' recommended settings, and at efSearch 1024 in separate rows labelled "not the authors' setting" |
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

- The pareto and disk records (quiet run 3: made at 282d174 with every bootstrap draw kept, DECISIONS 45; committed in 9a4cc28) have no interval where a curve sits at the end of its knob range: at 0.98 on GIST1M, at 0.99 on NSG (Budget Beam and one_shot) and at 0.92 on Vamana (Budget Beam). There the verdict against the best other rule is "unknown", or empty on Vamana at 0.92, which no other rule reaches (`pareto/vs_rule_*`).
- Where the gap to the oracle comes from: `docs/DIAGNOSIS.md` (task M0, half A only).
- The tuned rows (task V3: grid10, cap256 and their one_shot rivals; `tuned_pareto`, `tuned_disk`) have records from quiet run 5 (Nov 16), made at 9a60226 (msmarco1m), 5273e9b (msmarco1m_nsg), 9bceeb5 (msmarco1m_vamana) and 7c18039 (gist1m), which differ only in committed results, and committed in 5273e9b, 9bceeb5, 7c18039 and 32222f5 (`results/<exp>/tuned/pareto/`, `tuned/disk/`). Read from `tuned/pareto/` (`p99_vs_fixed`, `ms_at_target`, `vs_v1_*`):
  - cap256 changes v1's p99 only where the cap binds. It brings p99 within 1.5x fixed ef's at 0.97 on MS MARCO HNSW (1.48x [1.29, 1.65]; v1 2.08x) and NSG (1.23x [1.06, 1.44]; v1 2.39x), and at 0.99 on Vamana (1.08x, no interval; v1 3.34x). It does not at 0.95 on HNSW (1.87x) and NSG (1.79x), nor at 0.97 and 0.98 on Vamana (1.62x, 1.80x). It is out of range at 0.98 and 0.99 on HNSW and NSG (a plain search at L = 256 stops below), at 0.95 to 0.99 on GIST1M, and at 0.90 on Vamana. So the mid-term 1.5x claim holds at some targets with a tuned cap, not across the curve.
  - one_shot_cap256 is a stronger rival than the default one_shot. v1's time margin over it (the rival's ms at the target over v1's, point estimates) is 1.09x at 0.95 and 1.03x at 0.97 on MS MARCO HNSW, against 1.21x and 1.16x over one_shot (`vs_rule_*`, paired: 1.21x [1.15, 1.25], 1.16x [1.11, 1.24]); 1.12x and 1.02x on NSG against 1.23x and 1.16x; 1.03x and 1.06x on Vamana against 1.03x and 1.09x. In distances: 1.14x and 1.08x on HNSW (1.25x, 1.20x over one_shot). On GIST1M it is out of range at 0.95 and 0.97. These pairs had no paired interval in quiet run 5; `tuned_pairs` derives them (`results/<exp>/tuned/pairs/pareto/v1_vs_one_shot_cap256_*_seconds`, Nov 16): 1.09x [1.05, 1.14] at 0.95 and a tie at 0.97 (1.03x [0.99, 1.11]) on HNSW, 1.11x [1.07, 1.17] and a tie (1.02x [0.92, 1.53]) on NSG, 1.03x [1.00, 1.07] and 1.06x [1.01, 1.10] on Vamana. A capped one-shot with its cap chosen per target on half A is stronger still in distances at 0.90 to 0.95 on MS MARCO HNSW and NSG (next item).
  - `tuned_caps` was rerun after T1c (DECISIONS 56: caps 24 to 768 and none) on Nov 17, made at 11b9c40 (msmarco1m), 72a4432 (msmarco1m_nsg), 10b2bc1 (msmarco1m_vamana) and 8052b5f (gist1m), committed in 72a4432, 10b2bc1, 8052b5f and 0e92378. one_shot now chooses 48, 64 and 128 at 0.90, 0.92 and 0.95 on msmarco1m and msmarco1m_nsg, inside the list (on NSG at 0.92 and 0.95 they are the smallest caps that reach the target on half A, `no_smaller_cap_reaches`). Only msmarco1m_vamana at 0.92 sits at the end of the list (24, for both rules; one_shot at 24 is out of range there on half B). At 0.90, 0.92 and 0.95 one-shot at its chosen cap needs fewer distances on half B than one_shot_cap256: 1.10x, 1.13x and 1.08x on msmarco1m, 1.07x, 1.15x and a tie (1.06x [0.98, 1.12]) on NSG (`one_shot_chosen_vs_one_shot_cap256_*_ndist`). v1 still needs fewer distances than it: 1.04x [1.02, 1.05], 1.05x [1.02, 1.07] and 1.06x [1.03, 1.10] on msmarco1m, 1.04x [1.02, 1.06], 1.06x [1.03, 1.08] and 1.11x [1.07, 1.17] on NSG (`v1_vs_one_shot_chosen_*_ndist`). These margins are counted, and in quiet runs 3 and 5 v1's time margins sat below its distance margins, so in time it may be a tie or a loss; task T2 (`tuned_caps_timed`, DECISIONS 57) times these caps, not yet run. Its rows are a second night: its table prints the committed pareto and `tuned/pairs` values beside the re-timed ones, and a gap between them is run-to-run variation, not an effect of the caps. Budget Beam at its own chosen caps is within 0.01 of v1 in distances at those targets (DECISIONS 57), so it gets no timed capped row.
  - grid10 is a Vamana-only, low-target row: on Vamana it reaches 0.90, where v1 does not, and is 1.08x over v1 at 0.92 (no interval) and a tie in time at 0.95 (1.01x [0.99, 1.03]; 1.03x [1.01, 1.05] in distances); on MS MARCO HNSW and NSG it loses in time at 0.90 to 0.95 (0.95x to 0.98x), on GIST1M it ties or loses (0.98x at 0.97); above 0.95 it ties v1 or has no interval, except losses at 0.98 on HNSW (0.92x) and 0.97 on GIST1M.
  - Both changes were chosen by looking at results: grid10 on half A in V2a (`docs/V2.md`), the cap of 256 on MS MARCO HNSW half B with an older kernel (DECISIONS 14). They are labelled tuned rows (rule 4), never the headline. The default rows in `results/<exp>/tuned/` are a second timing of the pareto step's runs, kept only so that the tuned rows are paired with them in the same passes.
- The authors' DARTH and LAET ran on msmarco1m and gist1m (quiet run 4, cc2dffc and 5bc4ecb; `results/<exp>/baselines/table.txt`), not on NSG or Vamana (their code searches HNSW). Their own plain HNSW at equal recall over each method (distances; time against the faster plain search): on MS MARCO 0.87x to 1.32x and 0.66x to 1.12x for DARTH (declared targets 0.90 to 0.99), 0.83x to 1.26x and 0.69x to 1.15x for LAET (0.90 to 0.98; at 0.99 no multiplier reached the target on half A); on GIST1M 0.99x to 1.07x and 0.87x to 0.99x for DARTH, 0.99x to 1.00x and 0.92x to 0.98x for LAET (0.90 to 0.95; out of range above). DARTH's mean recall falls short of its declared target at 0.98 and 0.99 on MS MARCO (0.979, 0.985) and at 0.95 to 0.99 on GIST1M (0.9495 to 0.962). The vs_rule views still compare only rules on our kernel; the authors' ratios are within their codebase and are not folded into them. Their code runs on its own Faiss graph and kernel, has no per-query times and no expansion counts, and stops at efSearch 500; the LAET there is the DARTH authors' port (`docs/BASELINES.md`).
- DARTH+ (the DARTH README's default method) and the efSearch 1024 rows of DARTH, DARTH+ and LAET (task B3, DECISIONS 50) ran in quiet run 6 (made at a00d639 on msmarco1m and c4642b1 on gist1m, committed in c4642b1 and 5bcb2c5; `results/<exp>/baselines/`). Their own plain HNSW at equal recall over each method (distances; time against the faster plain search), at declared targets 0.90 to 0.99: on MS MARCO DARTH+ 0.71x to 1.11x and 0.50x to 0.96x, with mean recall 0.955 to 0.991 whatever the target; at efSearch 1024 ("not the authors' setting") DARTH 0.85x to 1.21x and 0.62x to 0.96x, DARTH+ 0.63x to 1.07x and 0.42x to 0.96x, LAET 0.67x to 1.11x and 0.52x to 0.95x. On GIST1M DARTH+ 1.00x to 1.04x and 0.93x to 0.98x (mean recall at most 0.963), DARTH+ at 1024 0.97x to 1.12x and 0.81x to 1.04x (at most 0.983), LAET at 1024 0.97x to 0.98x and 0.83x to 0.93x at 0.90 to 0.97 (out of range at 0.98 and 0.99). DARTH at 1024 on GIST1M was refused for memory (about 14.7 GiB against a 13 GiB budget), so it has no bar there. Above about 0.98 mean recall on GIST1M the authors' code has no bar.

- GIST1M (HNSW, pareto records of quiet run 3): 1.12x / 1.17x in time at equal recall at 0.95 / 0.97 (1.15x / 1.20x in distances). Ours captures 0.27 / 0.28 of the oracle's saving in distances there, against 0.53 to 0.62 on the three MS MARCO graphs. 0.98 has no interval and 0.99 is out of range.
- Time speedup is below the distance speedup. Before task K1 (Nov 15, DECISIONS 44) each distance cost the staged rules about 7% more than it cost fixed ef; the cause was the pile (`docs/AUDIT.md` section T). In the pareto records of quiet run 3, made with K1, Budget Beam's time speedup over fixed ef is still below its distance speedup at every target, by a factor of 1.01 to 1.05 (for example 1.33x against 1.39x at 0.95 on MS MARCO HNSW). The timed (calibrated) numbers cited below are from the earlier kernel.
- p99 latency is 1.4x to 2.3x fixed ef's (quiet run below: 1.76x / 1.93x on HNSW, 1.76x / 2.33x on NSG, 1.42x / 2.01x on Vamana at 0.95 / 0.97; the earlier provisional runs gave 1.4x to 2.1x on NSG and Vamana). The mid-term claim is within 1.5x.
- MS MARCO 1M, quiet run (`results/msmarco1m*/timed`, run at 91680df, committed in 1bcb629; calibrated view, so recalls differ by up to 0.7 points):
  - Faiss HNSW is 1.3x faster than our fixed ef (1.32x at 0.95 and 1.27x at 0.97, at 0.7 and 0.4 points higher recall): 0.165 vs 0.232 us per distance at 0.95, 0.173 vs 0.235 at 0.97. On HNSW our fixed ef was not the fastest plain search, so time speedups have to be read against Faiss HNSW (the pareto view does this). This is the pre-K1 kernel. In the pareto records of quiet run 3 (K1) fixed ef is the fastest plain search at every target in range on GIST1M, MS MARCO HNSW and NSG (`baseline` column; against Faiss HNSW, hnswlib and Faiss NSG).
  - The fair one_shot is close to Budget Beam in time: its service time is 9% / 13% above ours on HNSW, 16% / 0.4% on NSG and 6% / 5% on Vamana (0.95 / 0.97). On NSG at 0.97 it is a tie (1.70x vs 1.71x over fixed ef).
- Vamana at 95% recall (quiet run 3): 1.18x against one_shot's 1.14x in time, a paired 1.04x [1.00, 1.07] over it, verdict "win" by a lower end of 1.003 (`pareto/vs_rule_0.95_seconds`); modelled disk 1.29x against 1.25x, and a tie with one_shot_staged, the best other rule there (1.03x [1.00, 1.07], `disk/vs_rule_0.95_disk`). The oracle itself saves only 1.41x in distances there.
- The DARTH-style rule has the fewest queries below 0.8 recall; ours has more queries just under the target than fixed ef.
- About half of the oracle's saving is still uncaptured.
- Needs labelled training queries, and ground truth to set the price lambda.
- No library reference for Vamana on macOS. Disk results are modelled, not measured.
- So far one dataset, one embedding model, one machine (Apple Silicon).
- Placing near-target ladder points, and matching recall under load, use half B (stated in the code and `docs/DECISIONS.md` rows 24 and 29). In `loaded` this can only add work to Budget Beam.
- Faiss rows are timed per whole pass, so their intervals vary with the drawn passes and the recall at each point, not with each query's time.
- Near each target fixed ef and one_shot get two ladder points on each side, the other rules and the library references one (DECISIONS 40). A frontier takes the cheapest of its noisy times, so more points can only favour fixed ef and one_shot. Before R1 (Nov 15) fixed ef ran at every integer ef in the 0.3-point window, which favoured it more.
- Run time of `pareto` and `disk`: with the every-integer window, fixed ef's ladder had 700 points on MS MARCO HNSW, 588 on NSG, 413 on GIST1M and 279 on Vamana (planned from the Nov 14 caches), and one step took hours. R1 keeps at most four near-target points per target for fixed ef, and `disk` reuses pareto's timings from the same commit and config (DECISIONS 41). Both steps print their planned points and an estimated run time; quiet run 3's run times are not recorded.
- Some targets are out of reach: on GIST1M a plain search at L = 1024 reaches 0.982 on half B, so 0.99 has no cost for anyone, and 0.98 sits at the very end of every curve. On Vamana the first checkpoint is already at 0.917, so the staged rules have no cost at 0.90 (Budget Beam has one at 0.92, the others do not). On NSG Budget Beam's ladder now ends at price 0 (DECISIONS 42) and reaches 0.9901, the end of the grid: in quiet run 3 it has a cost at 0.99 (0.99x in time over fixed ef, no interval), where before its most thorough knob (price 1e-7) stopped at 0.98996.
- On Vamana fixed ef cannot be placed within 0.3 points of 0.90 or 0.92: one integer ef moves recall by 0.44 and 0.33 points there. These brackets are printed as knob limits.
- The best other rule is chosen on the point estimate, then its ratio gets an interval; a different rival could be cheapest in some bootstrap draws.
- k (task K, not yet run). At k = 100 the one-shot rule's need model is trained on
  the first checkpoint with perfect recall, and a query that never reaches it is
  labelled twice the last list size. In an untimed probe of 500 training queries at
  L = 1024 (not a record), 69.6% reached perfect recall@100 on MS MARCO and 30.6% on
  GIST1M (94.6% and 88.6% at k = 10), so at k = 100 the label is censored for 30% of
  MS MARCO and 69% of GIST1M training queries, and one_shot may be weaker than at
  k = 10, which would flatter Budget Beam's margin over it; the policy is the default,
  unchanged. At k = 100 mean recall at L = 1024 was
  0.990 (MS MARCO) and 0.967 (GIST1M), so 0.99 there and 0.97 to 0.99 on GIST1M will be
  out of range. At k = 1 the equal-tail view on the share below 0.8 repeats the
  equal-mean view and recall_p5 is 0 or 1. The k runs search the k = 10 graph, so k is
  the only change, but the defaults (model size, horizons) were chosen at k = 10.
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
