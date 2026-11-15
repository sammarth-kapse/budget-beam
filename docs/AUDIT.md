# Audit A1: does the evaluation report what it claims?

> Follow-up (task A2a): items 1, 3, 5, 7, 8, 10 and 12a to 12c are addressed in the code;
> `docs/DECISIONS.md` rows 24 to 33 say how. The `results/msmarco1m` records cited below
> now live in `results/msmarco1m_cap256_oldkernel/`. Follow-up (task A2b): the paired interval
> against the best other rule (item 7) and items 12e, 12f, 12g and 12j are addressed;
> `docs/DECISIONS.md` rows 34 to 39 say how. Follow-up (task K1): section T's causes (b) and
> (d) are addressed (the pile is one heap per checkpoint, `bb/pile.h`) and the kernel's memory
> access is faster, with every distance and feature unchanged; `docs/DECISIONS.md` row 44.
> The text below is the audit as written.

This is a read-only audit of commit `315528e` (Nov 14, 2026) against "Open audit questions" in
`docs/EVAL.md`. Each answer cites code as `file:line` or cites committed records under
`results/`. No step was run. The derived numbers come from small scripts that read the
committed JSON only; the scripts are not committed, and the text says how each number was
computed. "BB" means Budget Beam. Verdicts are **ok**, **inflates ours**, **deflates ours**
and **unknown**.

## Summary

| # | Question | Verdict | Finding |
| --- | --- | --- | --- |
| 1 | Disjoint train / A / B queries | unknown | A and B, and A1 and A2, are disjoint by construction. GIST train and test rows are disjoint by construction. MS MARCO cannot be checked from the repo. Nothing asserts any of this on real data. |
| 2 | Who picks knobs, who is reported | ok | Knobs are always picked on half A and results are always reported on half B. The `pareto` and `disk` steps read cost at the exact target on B, the same way for every policy. |
| 3 | Pareto interpolation and brackets | unknown (about ±2%) | Log cost is interpolated linearly in mean recall. No bracket meets the 0.3-point guard: widths are 0.43 to 1.81 points. A curvature check moves BB's time speedup by -2.3% to +1.9%. |
| 4 | Timed time includes features and model | ok | The whole `run_query` is inside the stopwatch for every policy. `one_shot` pays extra work it does not need (Q8). |
| 5 | Interleaving, repeats, statistic | unknown | Runs are interleaved by pass in a fixed order (fixed first, BB last), with 3 reps. Each query keeps its minimum time and the mean of those minima is reported. Reference rows are timed in a separate call. |
| 6 | Open loop, queue wait, capacity | ok | Arrivals follow a timetable and latency is measured from the scheduled arrival. Capacity is the fixed-ef server's saturated throughput. |
| 7 | Confidence intervals | inflates ours (confidence) | Intervals are paired bootstraps over queries only, never over runs. Two GIST runs of the same comparison give disjoint intervals. No step computes a paired interval for BB against the best other rule. |
| 8 | Same data, budget, knob density for rivals | inflates ours (small) | Rivals get the same training traces and forest size. `one_shot` pays staged and feature costs at every stage and is rounded up to the 19-size grid. `patience` has 18 integer knobs. |
| 9 | Ties at rank k | ok | One tie-aware rule, the same everywhere. |
| 10 | Same graph, entry, kernel, flags | ok (policies) / unknown (reference) | All policies share one searcher. The hnswlib reference has no SIMD on arm64, so beating it is a weak check. `pareto` has no reference row. |
| 11 | Defaults chosen on test results | inflates ours (MS MARCO HNSW only, small) | Step, distance pricing and no cap were picked on msmarco1m half B. GIST, NSG and Vamana ran with frozen defaults. |
| 12 | Anything else | see section 12 | The committed msmarco1m records are the cap-256 variant. The `loaded` step is not at equal recall. Records do not identify their config. Details below. |
| T | Why a distance costs BB about 7% more | not the model; staged search | Every staged rule pays the same extra per distance. It levels off near 30 ns once searches are deep. Section T has the details. |

## 1. Are training, calibration and reporting queries disjoint?

- **A vs B.** `split_ab` (`calibrate.py:30-32`) splits one permutation of the test queries,
  so the halves are disjoint by construction. A1 and A2 come from a permutation of A
  (`calibrate.py:45-47`). The split is made in `setup.py:172`.
- **Train vs test.** The models see only `traces["train"]` (`setup.py:169`), and A and B
  are subsets of `traces["test"]`. For GIST, train and test rows are drawn without
  replacement from the learn set (`data/gist.py:30-36, 70-72`). Disjoint rows do not rule
  out duplicate vectors, and no code checks for duplicates.
- **MS MARCO.** No committed code built `msmarco1m.npz`: `scripts/embed_msmarco.py:5` says
  "NOT YET RUN", and so does `CLAUDE.md`. The script would split one draw without
  replacement (`scripts/embed_msmarco.py:55, 65`). Whatever actually built the bundle cannot
  be checked from the repo, and that includes duplicate query texts or passages.
- **Asserted?** Only `tests/test_vecs_and_gist.py:80`, on a synthetic GIST import. Nothing
  asserts disjointness on a real bundle, and nothing asserts it for A and B. The guard in
  `docs/EVAL.md:53` ("a test asserts it") is not true as written.

Verdict: **unknown**. The code is right by construction, but the MS MARCO bundle cannot be
verified and nothing is asserted.

## 2. For each step, which queries choose the knob and which are reported?

| Step | Knob chosen on | Reported on |
| --- | --- | --- |
| `offline` | Half A, inner margin (`offline.py:19-21`, `calibrate.py:44-52`) | All of half B, 2,500 queries (`offline.py:34`) |
| `timed` | Half A, same calibration (`timed.py:47`) | `half_b[:2500]`, which is all of B (`timed.py:41`) |
| `pareto` | Cheapest knob reaching each of 13 recall levels on all of A, no margin (`pareto.py:22, 27-32, 84`) | Live curves on B; cost read at exactly the target on B (`pareto.py:80-87, 55-69`) |
| `disk` | As `pareto` (`disk.py:67`) | As `pareto` |
| `loaded` | Fixed and BB only, calibrated on A at `load.target` (`loaded.py:46-49`) | Requests drawn with replacement from all of B (`loaded.py:22`, `server/load.py:27`); capacity from B (`loaded.py:35-39`); first 10% of requests dropped (`loaded.py:25`) |
| `tail`, `jump` | Half A (`tail.py:46`) | B (`tail.py:38-40`) |
| `model_size` | Retrains on train, then runs `offline` and `timed` (`model_size.py:34-38`) | B |

In `pareto` and `disk`, the operating point (exactly the target) is placed using B, the
same way for every policy. `docs/EVAL.md:54` allows this if it is stated, and the
`pareto.py:6-7` docstring states it. The oracle sees B's true recall by design
(`policies.py:196-204`).

Verdict: **ok**.

## 3. How does `pareto` interpolate, and how wide is each bracket?

**Method.** `cost_at` (`evaluate.py:58-67`) builds a frontier over the curve points, which
are mean recall and mean cost over the 2,500 B queries (`evaluate.py:48-55`). Points are
sorted by recall, and each is priced at the cheapest cost among points with at least its
recall. It then interpolates **log cost linearly in mean recall** between the two
neighbouring points, and returns NaN outside the curve. `speedup_at` (`evaluate.py:70-90`)
resamples queries 1,000 times and re-reads both curves on the same resample, so the interval
is paired. Resamples where a curve misses the target are dropped (`evaluate.py:89`).
`below_80_at_target` interpolates linearly over the raw points, with no frontier
(`pareto.py:59-65`).

**Ladder.** Every policy, fixed ef included, uses the same 13 levels from 0.90 to 0.99,
0.75 points apart (`pareto.py:22, 84`). The guard "fixed ef uses every integer ef near a
target" (`docs/EVAL.md:49`) is not implemented. On GIST the fixed ladder jumps from 350 to
416, skipping 371 and 393 from its own fine grid (`config.py:27-33`).

**Brackets.** These come from `results/<exp>/pareto/curve_<policy>.json` using the frontier
above; no endpoint was repriced. "Gap below / above" is the distance in recall points from
the target to each neighbour. "Dist ×" is the distance-count ratio between the upper and
lower point; time ratios agree within 2%. Knob units are ef for fixed, log2 offset for
one_shot, recall target for recall_target, checkpoints for patience and λ for budget_beam.
The guard asks for a point within 0.3 points on each side. **No row meets it.**

| Graph | Target | Policy | Lower point (knob → recall) | Upper point (knob → recall) | Gap below / above | Width | Dist × |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gist1m | 0.95 | fixed | 350 → 0.9448 | 416 → 0.9531 | 0.52 / 0.31 | 0.83 | 1.151 |
| gist1m | 0.95 | one_shot | 0.06 → 0.9430 | 0.26 → 0.9503 | 0.70 / 0.03 | 0.73 | 1.112 |
| gist1m | 0.95 | recall_target | 0.9325 → 0.9424 | 0.9425 → 0.9509 | 0.76 / 0.09 | 0.85 | 1.111 |
| gist1m | 0.95 | patience | 5 → 0.9469 | 6 → 0.9646 | 0.31 / 1.46 | 1.77 | 1.195 |
| gist1m | 0.95 | budget_beam | 1.675e-5 → 0.9448 | 1.382e-5 → 0.9510 | 0.52 / 0.10 | 0.62 | 1.100 |
| gist1m | 0.97 | fixed | 591 → 0.9679 | 746 → 0.9746 | 0.21 / 0.46 | 0.67 | 1.205 |
| gist1m | 0.97 | one_shot | 0.78 → 0.9659 | 1.26 → 0.9734 | 0.41 / 0.34 | 0.76 | 1.182 |
| gist1m | 0.97 | recall_target | 0.965 → 0.9674 | 0.98 → 0.9740 | 0.26 / 0.40 | 0.66 | 1.195 |
| gist1m | 0.97 | patience | 6 → 0.9646 | 7 → 0.9718 | 0.54 / 0.18 | 0.73 | 1.110 |
| gist1m | 0.97 | budget_beam | 7.756e-6 → 0.9651 | 4.524e-6 → 0.9736 | 0.49 / 0.36 | 0.85 | 1.238 |
| msmarco1m_nsg | 0.95 | fixed | 77 → 0.9427 | 92 → 0.9505 | 0.73 / 0.05 | 0.78 | 1.146 |
| msmarco1m_nsg | 0.95 | one_shot | -0.56 → 0.9498 | -0.32 → 0.9562 | 0.02 / 0.62 | 0.65 | 1.130 |
| msmarco1m_nsg | 0.95 | recall_target | 0.8975 → 0.9481 | 0.915 → 0.9550 | 0.19 / 0.50 | 0.70 | 1.152 |
| msmarco1m_nsg | 0.95 | patience | 3 → 0.9334 | 4 → 0.9515 | 1.66 / 0.15 | 1.81 | 1.424 |
| msmarco1m_nsg | 0.95 | budget_beam | 8.123e-5 → 0.9448 | 6.204e-5 → 0.9504 | 0.52 / 0.04 | 0.56 | 1.111 |
| msmarco1m_nsg | 0.97 | fixed | 164 → 0.9645 | 233 → 0.9721 | 0.55 / 0.21 | 0.76 | 1.341 |
| msmarco1m_nsg | 0.97 | one_shot | 0.24 → 0.9671 | 0.68 → 0.9736 | 0.29 / 0.36 | 0.65 | 1.258 |
| msmarco1m_nsg | 0.97 | recall_target | 0.9475 → 0.9663 | 0.9675 → 0.9742 | 0.37 / 0.42 | 0.79 | 1.303 |
| msmarco1m_nsg | 0.97 | patience | 6 → 0.9699 | 7 → 0.9758 | 0.01 / 0.58 | 0.59 | 1.228 |
| msmarco1m_nsg | 0.97 | budget_beam | 2.031e-5 → 0.9693 | 1.330e-5 → 0.9736 | 0.07 / 0.36 | 0.43 | 1.281 |
| msmarco1m_vamana | 0.95 | fixed | 29 → 0.9467 | 34 → 0.9528 | 0.33 / 0.28 | 0.61 | 1.110 |
| msmarco1m_vamana | 0.95 | one_shot | -1.4 → 0.9496 | -1.0 → 0.9564 | 0.04 / 0.64 | 0.68 | 1.108 |
| msmarco1m_vamana | 0.95 | recall_target | 0.835 → 0.9478 | 0.875 → 0.9556 | 0.22 / 0.56 | 0.78 | 1.143 |
| msmarco1m_vamana | 0.95 | patience | 2 → 0.9473 | 3 → 0.9624 | 0.27 / 1.24 | 1.52 | 1.356 |
| msmarco1m_vamana | 0.95 | budget_beam | 1.105e-4 → 0.9482 | 7.816e-5 → 0.9550 | 0.18 / 0.50 | 0.68 | 1.093 |
| msmarco1m_vamana | 0.97 | fixed | 65 → 0.9691 | 97 → 0.9776 | 0.09 / 0.76 | 0.85 | 1.357 |
| msmarco1m_vamana | 0.97 | one_shot | -0.24 → 0.9694 | 0.06 → 0.9747 | 0.06 / 0.47 | 0.53 | 1.164 |
| msmarco1m_vamana | 0.97 | recall_target | 0.93 → 0.9690 | 0.9475 → 0.9737 | 0.10 / 0.37 | 0.47 | 1.211 |
| msmarco1m_vamana | 0.97 | patience | 3 → 0.9624 | 4 → 0.9717 | 0.76 / 0.17 | 0.93 | 1.320 |
| msmarco1m_vamana | 0.97 | budget_beam | 3.35e-5 → 0.9700 | 1.954e-5 → 0.9759 | 0.00 / 0.59 | 0.60 | 1.199 |

Each curve has 11 to 13 distinct points; patience has only 5 to 7. The oracle's curve is
not saved (only its at-target rows are), so its brackets cannot be printed from the records.
It uses 120 prices and keeps the ones with recall between 0.88 and 0.995
(`pareto.py:45-52`).

**What the wide brackets could do.** A chord overstates cost on a curve that is convex in
log cost, and understates it on a concave one. To estimate the effect, I fitted a quadratic
in (mean recall, log cost) to the four frontier points nearest each target and read it at
the target. The time speedups vs fixed below are the chord value in the record, then the
quadratic value:

| Graph | Target | BB, chord → quadratic | Best other rule, chord → quadratic |
| --- | --- | --- | --- |
| gist1m | 0.95 | 1.064 → 1.063 | recall_target 0.932 → 0.929 |
| gist1m | 0.97 | 1.054 → 1.059 | recall_target 1.001 → 0.998 |
| msmarco1m_nsg | 0.95 | 1.364 → 1.390 | one_shot 1.067 → 1.089 |
| msmarco1m_nsg | 0.97 | 1.507 → 1.476 | one_shot 1.236 → 1.235 |
| msmarco1m_vamana | 0.95 | 1.162 → 1.158 | one_shot 1.099 → 1.099 |
| msmarco1m_vamana | 0.97 | 1.436 → 1.403 | one_shot 1.251 → 1.238 |

The fit is itself a model. Even so, it shows the brackets can move a headline by about 2%
in either direction. At 0.97 on NSG and Vamana the chord flatters BB by about 2%; at 0.95
on NSG it understates BB by about 2%.

Verdict: **unknown**, about ±2%. The guard is violated on every row.

## 4. Does timed service time include features and model inference?

Yes. `time_batch` times each whole `run_query` call (`runner.cpp:141-146`). That call
extracts features after every stage (`runner.cpp:55, 76`) and calls the policy at every
checkpoint (`runner.cpp:63-69`); the BB forest is evaluated inside `ratio_at`
(`policy.cpp:28-38`). Fixed ef has no policy, so it extracts no features
(`runner.cpp:45`) and keeps no pile (`runner.cpp:50`); it needs neither. The HNSW descent
and the top-k copy are timed for every policy. Every timed record has
`live_matches_replay` True.

There are two caveats. First, `checks_mean` counts policy calls, not forest calls: BB
evaluates up to 4 horizons per checkpoint (`policy.cpp:52-54`), so the table understates
its model calls. Second, `one_shot` also pays features and staged search at every
intermediate stage (`runner.cpp:74-77`); see Q8.

Verdict: **ok**.

## 5. Interleaving, repeats, statistic

- **Order.** Each rep runs every (schedule, policy) over all queries before the next
  (`runner.cpp:137-153`). The order is the dict order of the runs: config order in `timed`
  (`timed.py:49`), and every ladder point of fixed, then one_shot, recall_target,
  patience and budget_beam in `pareto` (`pareto.py:85`). So fixed is always first and BB
  always last in a pass. The order is never shuffled or reversed.
- **Repeats.** `reps = 3` in every config. One warm-up pass of 50 queries runs every
  configuration first (`timing.py:22`).
- **Statistic.** Each query keeps its fastest of the 3 passes (`runner.cpp:146`).
  Records report the mean and p99 of these per-query minima.
- **Reference rows.** hnswlib is timed the same way but in a separate call after the
  policies (`timed.py:67-69`, `hnsw_builder.cpp:85-111`). Faiss is timed as the fastest
  whole Python pass divided by the number of queries, so it has no p99
  (`faiss_nsg.py:70-90`).

A drift within a pass (thermal state, background load) would hit the later runs, which
are the adaptive rules, and min-of-3 does not remove a position effect that repeats every
rep. The records show run-level swings of about 7% (section T).

Verdict: **unknown**. The direction is not measured, and the records are labelled
provisional because the machine was not quiet.

## 6. Load generator, queue wait, capacity

- **Open loop.** Poisson arrival times are drawn up front (`server/load.py:16-19, 28`),
  and a dispatcher releases each request at its scheduled time whether or not workers are
  free (`server.cpp:58-65, 101-104`).
- **Latency** is completion time minus scheduled arrival (`server.cpp:94`), so queue wait
  counts. Workers spin on the queue (`server.cpp:35-49`), with 7 workers plus the
  dispatcher on 8 P-cores.
- **Capacity** is 30,000 requests released at t = 0 to the fixed-ef server at its
  calibrated knob, divided by the time of the last completion (`loaded.py:29-39`). Load
  levels are fractions of that capacity (`loaded.py:60`). BB's own capacity is not
  measured.
- **Reporting.** The table shows the median over 3 seeds and the spread of p99. There is
  no interval.

Verdict: **ok**. The comparison is not at equal recall; see 12c.

## 7. Confidence intervals

- `offline`, `timed` and `tail` use `paired_ratio_ci` (`evaluate.py:33-45`): 2,000
  resamples of whole queries, as a ratio of means. `pareto` and `disk` use `speedup_at`,
  with 1,000 resamples that re-read both curves (`evaluate.py:70-90`). Both are paired over
  queries; neither covers variation between runs.
- **Run-to-run variation is larger than the intervals.** On GIST at 0.95, at the same
  commit, on the same queries and within 0.04 recall points:
  - `timed`: BB 1.110x [1.093, 1.127].
  - `pareto`: BB 1.064x [1.036, 1.092].

  The intervals do not overlap. Fixed's time per distance at ef 393 was 0.392 us in the
  timed run, against 0.363 to 0.365 us at ef 350 and 416 in the pareto run. At ef 746,
  timed in both runs, the two agree within 0.3% (3.974 vs 3.963 ms).
- **No paired interval for BB against the best other rule.** Every speedup in the code is
  "vs fixed" (`offline.py:48-49`, `timed.py:57`, `pareto.py:62-68`, `disk.py:49-54`).
  `docs/EVAL.md` rule 3 cannot be applied as written. Calling overlapping intervals vs fixed
  a tie is probably conservative, because both ratios share the fixed denominator, but it is
  not the test the rule asks for.
- `loaded` has no intervals.

Verdict: **inflates ours** in confidence (the intervals are too narrow), not in point
estimates.

## 8. Do the rival rules get the same data, model budget and knob density?

- **Training data.** All three forests are fitted on the same train traces
  (`model/train.py:91-102`). The gain table subsamples half the queries per horizon
  (`model/train.py:68-81`); the recall model uses every (query, stage) pair, and the need
  model uses stage 0 of every query.
- **Model budget.** All three use the same settings: 30 trees, 15 leaves, learning rate
  0.15, `min_child_samples` 50 (`model/gbdt.py:19-20`). BB spends up to 4 calls per
  checkpoint, and that cost is in its time.
- **Knob density.** BB has 300 prices (`policies.py:125`). recall_target has 221 targets
  (`policies.py:151`). one_shot has 400 offsets, but its stops are quantised to the 19
  grid sizes (`policies.py:176-179`). patience has 18 integers (`policies.py:186-187`).
  Fixed has 79 list sizes 6% apart (`config.py:27-33`). In `pareto`, patience fills only
  5 to 7 ladder levels, so its brackets are the widest (1.5 to 1.8 points at 0.95).
- **Handicaps on one_shot.** It decides once but still runs every intermediate stage,
  with features and the pile (`runner.cpp:45, 50, 74-77`); this is a time cost only. Its
  label is the first grid size with perfect recall@10, or 2,048 if none
  (`model/train.py:84-88`). That label is coarse and censored, and the stop rounds up to
  the next grid size (`policy.cpp:101-104`). LAET predicts a continuous budget.
- **Handicap on patience.** It reads one feature (`policy.cpp:109`) but pays for all 21.
- **recall_target** is checked at every checkpoint, like BB. That is not a handicap.
- **Missing comparison.** The official DARTH and LAET code has not been run (tasks B1 and
  B2), so "the stronger of the two" cannot yet be the bar.

Verdict: **inflates ours**, a small effect and mostly in time against one_shot. At Vamana
0.95, BB vs one_shot is 1.16x vs 1.10x, and one_shot's avoidable staged cost there is of
the same order (3% per distance, section T).

## 9. Exact distance ties at rank k

`tie_aware_recall` (`metrics.py:7-20`) counts a returned item if its distance is at most
the exact k-th distance × (1 + 1e-5) + 1e-6. It is the only recall function, used for
traces (`traces.py:69, 76`), timed runs (`timing.py:28`), reference rows (`timed.py:30`)
and the GIST import check (`data/gist.py:51`). Ground truth is brute force, and the k
winners' distances are recomputed directly (`data/ground_truth.py:23-28`).

Minor: the GIST import check is one-sided. It cannot detect a true neighbour that our exact
search missed, which would make the k-th distance too large.

Verdict: **ok**.

## 10. Same graph, entry point, kernel and compiler flags

- **Policies.** All policies run on one `Graph` (`setup.py:147-151`) through one
  `Searcher` and `Scratch` per timing call (`runner.cpp:128-130`). They share the HNSW
  descent and entry (`searcher.cpp:65-108`) and `l2sq` (`distance.h:14-31`). Fixed differs
  only in skipping the pile and features (`runner.cpp:45, 50`).
- **hnswlib reference.** Compiled inside `bb_core` with the same flags
  (`CMakeLists.txt:13-21, 43-55`, Release -O3). But hnswlib v0.8.0 has hand-written SIMD
  distances only for x86 (`hnswlib/hnswlib.h:12-17` in the fetched sources). On arm64 it
  runs the plain one-accumulator loop (`hnswlib/space_l2.h:7-19`) and builds a
  `priority_queue` per query. Our fixed ef is 10 to 16% faster than it in the timed
  records (e.g. gist1m 0.95: 2.485 vs 2.738 ms; 0.97: 3.974 vs 4.61 ms). That shows our
  baseline is not slow; it does not show the baseline is as fast as a plain search can be
  on this chip.
- **Faiss reference.** A prebuilt wheel with its own flags, timed per whole Python pass. It
  seeds its list with random nodes, which is a different search. Ours is 15 to 19% faster
  (msmarco1m_nsg: 0.412 vs 0.475 ms, 0.855 vs 1.017 ms).
- **Vamana** has no reference row.
- **Headline view.** `pareto`, the headline view, has no reference row. `docs/EVAL.md`
  rule 2 ("whichever is faster") is checked only at the calibrated ef in `timed`.

Verdict: **ok** for policy against policy. **unknown** for the library check: a faster
plain kernel would shrink every distance and leave the staged bookkeeping (section T) as a
larger share.

## 11. Which defaults were chosen by looking at test results?

- **Model size, 30 trees × 15 leaves** (`docs/DECISIONS.md` row 7). It was picked on a
  synthetic rehearsal (`docs/DESIGN.md`), then checked on msmarco1m half B
  (`results/msmarco1m/model_size`, at `6fb4031`, an older kernel). There, 60 × 15 was
  faster at 0.95 (1.41x vs 1.38x) and 30 × 7 tied.
- **Step over jump, distance over time pricing, no cap** (rows 12 to 14). These were
  picked on msmarco1m HNSW timed runs on half B (`results/msmarco1m/jump`, `tail`, at
  `47c442d`). Most were ties. No cap was chosen because it had the higher mean speedup on
  B (1.65x vs 1.53x at 0.97).
- **`load_gain: 0.5`.** No sweep appears in the records, so its origin is unknown.
- **Unrecorded choices.** The grid, the horizons, the 21 features, the GBDT settings,
  the knob ranges and the ladder levels have no record of how they were chosen. They are
  probably from the ESCI pilot, which is not in the repo.
- **Other graphs and datasets.** GIST, NSG and Vamana ran with the frozen defaults: their
  configs say so, and their records were made after the defaults were set. NSG's R = 32 is
  the pilot's value; Vamana uses the library defaults.

Verdict: **inflates ours** on MS MARCO HNSW only, and slightly, since most of the choices
were ties. ok elsewhere.

## 12. Anything else that could make BB look better or worse

**12a. The committed msmarco1m HNSW records are not the default configuration**
(mixed: lower mean, flattered p99). `results/msmarco1m/{offline,timed,pareto}` were written
at HEAD `70b26ef`, whose `configs/msmarco1m.yaml` had `cost: time` and
`budget_beam: {max_list: 256}`. The config was switched to the default at `1cadb2f`, and the
records were not rerun. The timed BB rows match `results/msmarco1m/jump/*_step+cap256.json`
exactly in knob, recall and checks (e.g. 0.97: λ = 1.2311e-5, recall 0.97204, 7.6208 checks).
The highest p99 on BB's pareto ladder is 1.357 ms; the uncapped `tail` row has 1.847 ms. So
these rows are the cap-256 variant. Whether pricing was by time cannot be told from the
records. The cap lowers the mean speedup (`docs/DECISIONS.md` row 14) and flatters p99.

**12b. Records do not identify the code and config that produced them** (unknown).
`write_record` stores HEAD's short sha, not the config and not whether the tree was dirty
(`records.py:20-28`). Several record sets came from uncommitted code:
- msmarco1m `pareto` at `70b26ef` predates the commit that added the pareto step
  (`f7e00c4`).
- msmarco1m `loaded` at `47c442d` uses 7 workers, levels up to 1.8 and load control, none
  of which is in that commit's config.
- NSG records at `e05f565` predate the tie-break kernel (`358a11f`).

**12c. The `loaded` step compares calibrated knobs, not equal recall** (inflates ours, small).
BB's recall is 0.08 to 0.09 points below fixed on GIST, and 0.16 points below on msmarco1m,
at every load level (`results/*/loaded/*.json`). By the fixed curve's local slope near 0.97,
that difference is worth about 2.5% (GIST) and 7% (msmarco1m) of fixed's work.

**12d. The extra time per distance** (deflates ours in time vs fixed; fair between rules).
Section T.

**12e. The overhead view is missing** (inflates ours in reporting). `checks_mean` counts
checkpoints, not forest calls, and no record gives the time spent in features or the
model. `docs/EVAL.md` asks for both.

**12f. The cost of the method is not recorded** (inflates ours by omission). No record
gives ground-truth, tracing or training time, training-query count or model size. Fixed ef
needs none of these.

**12g. The oracle prices distances** (`policies.py:202`) (inflates ours, minor). Its
expansion and read savings are therefore not the ceiling for expansions or reads, so BB's
share of the oracle in those units is overstated.

**12h. The disk numbers are modelled** (unknown). Reads are expansions × sectors
(`disk.py:31-42`), and `t_read` is a queue-depth-1 mean. With no node cache, the reads that
both rules spend near the entry are counted in full; a cache would take an equal number
off each query and raise BB's read ratio. The CPU term is full-precision in-memory time,
whereas DiskANN steers with PQ distances. Beam overlap is not modelled. The net direction
is unknown.

**12i. GIST test queries come from the learn set** (unknown). They are in-distribution,
and the official 1,000 queries are used only to check the import. Out-of-distribution
queries, where `docs/SCOPE.md` says DARTH is weaker, are untested.

**12j. Docs that claim more than the code does** (inflates ours in the docs):
- `docs/EVAL.md:53` says a test asserts disjointness; no such test exists for real data.
- `docs/EVAL.md:49` says fixed ef uses every integer ef near a target; the code does not.
- `CLAUDE.md` known gaps say the GIST loader never ran on real files and that `loaded`
  was only smoke-tested, yet gist1m records exist, `loaded` included.
- `docs/PLAN.md` "State" quotes calibrated-view speedups (1.43x and 1.67x) from older
  runs, not pareto numbers.

**12k. Single machine, provisional timings.** On GIST, fixed's p99 under load ranges from
8.8 to 51.9 ms across seeds at 0.5 load (`results/gist1m/loaded/0.5_fixed.json`). The
machine was not quiet.

## T. Why a distance costs BB about 7% more than it costs fixed ef

**What the records show.** The ratio below is each policy's time per distance computation
divided by fixed's. In `pareto` it is `dist_speedup / time_speedup` from the at-target
records; in `timed` it is `(svc_ms_mean / dist_mean)` divided by fixed's.

| Graph | View | one_shot | recall_target | patience | budget_beam |
| --- | --- | --- | --- | --- | --- |
| gist1m | pareto 0.95 | 1.082 | 1.086 | 1.091 | 1.078 |
| gist1m | pareto 0.97 | 1.076 | 1.078 | 1.080 | 1.076 |
| gist1m | timed 0.95 | 1.053 | 1.027 | 1.035 | 1.024 |
| gist1m | timed 0.97 | 1.074 | 1.075 | 1.077 | 1.074 |
| msmarco1m_nsg | pareto 0.95 | 1.072 | 1.090 | 1.087 | 1.070 |
| msmarco1m_nsg | pareto 0.97 | 1.094 | 1.106 | 1.102 | 1.094 |
| msmarco1m_nsg | timed 0.95 | 1.080 | 1.095 | 1.103 | 1.074 |
| msmarco1m_nsg | timed 0.97 | 1.093 | 1.106 | 1.110 | 1.096 |

For comparison, Vamana is at 1.03 to 1.08.

**Shape.** I compared each curve point against fixed's time per distance at the same mean
distance count, interpolated in log distance along fixed's curve. The extra per distance
is:
- **GIST: flat**, about 30 ns (+8.1% to +8.6%) along BB's whole curve, and the same for
  one_shot and patience.
- **NSG: rising**, from 7 ns (+3%) at BB's cheapest knob to 27 ns (+11.6%) at its most
  thorough. one_shot and patience follow the same path.
- **Vamana:** 2 to 27 ns (+1% to +11.5%).

So the extra levels off near 27 to 30 ns per distance once searches are deep, on 960-d and
384-d data alike. All of GIST's settings are deep (fixed needs ef 200 to 750), and BB makes
13 to 16 checkpoints per query there.

**What this rules out.**
- **The gain model.** patience calls no model and one_shot calls one per query, yet both
  pay as much per distance as BB, or more. An upper bound for BB is checkpoints × 4 calls ×
  0.151 us (the 30 × 15 call cost in `results/msmarco1m/model_size/0.95_30x15.json`). That
  is at most 0.37% of service time on GIST and 1.14% on NSG, which is at most about 5% and
  20% of the extra. The call cost was measured in a warm batch at an older commit; a cold
  forest in the live loop may cost more.
- **Costlier expansions.** Staged runs do no more expansions per distance than fixed
  (GIST: 0.053 to 0.066 vs 0.055 to 0.070).
- **A recall mismatch.** The ratios are taken at equal recall.

**Work only staged runs do** (fixed sets `keep_pile = false`, `runner.cpp:50`, and calls
no features, `runner.cpp:45`):
- (a) Every scored node that misses the results, and every evicted result, is appended to
  the pile (`searcher.cpp:126, 135`).
- (b) At every checkpoint, `widen` runs `nth_element` over the whole pile, copies the tail,
  and pushes the selected entries into both heaps (`searcher.cpp:141-158`). The pile holds
  nearly every scored node outside the results, so a query pays roughly the sum, over its
  checkpoints, of the distances done so far. That sum is about one times the final count
  for a query that stops at the first checkpoints, and approaches g / (g - 1) ≈ 5 times on
  a 25% grid. This rise-then-level-off shape matches the records.
- (c) Nodes evicted while still waiting in candidates get a second heap entry
  (`searcher.cpp:150-151`), skipped when popped (`searcher.cpp:183`).
- (d) Features at every checkpoint (`features.cpp:53-104`): a scan of all L results, plus a
  scan of the pile whenever the worst result is within 10% of d_k (`features.cpp:31-41`);
  two O(k²) overlaps; five log calls. The results scan is O(L) per checkpoint, which is too
  small per distance to give 30 ns. The pile scan is not, when it triggers.
- (e) The policy call and checkpoint bookkeeping (`runner.cpp:63-69`). one_shot pays
  (a) to (d) at every stage too (`runner.cpp:74-77`).

**Effects outside the staged code.**
- (f) **Depth mix.** Fixed's own time per distance rises 2.1% per doubling of ef on GIST and
  1.2% on NSG. Adaptive rules move work into a few queries that run to L = 1024, which is
  1.4 doublings above fixed's GIST ef of about 390 and 3.5 above its NSG ef of about 90.
  That accounts for at most about 3% (GIST) or 4% (NSG). It also cannot explain the flat
  30 ns on GIST.
- (g) **Pass order.** Fixed runs first in every pass (Q5), so a slowdown during a pass would
  add the same penalty to every staged rule. It would not, however, give each policy's
  block the same rise along its own ladder, as seen on NSG and Vamana. Run-level swings of
  this size do occur: in the GIST timed run, fixed at ef 393 was 7% slower per distance than
  the pareto run implies, and in that run BB's gap was 2.4%, not 7.8%.

**Conclusion from code and records.** The extra cost belongs to staged search, and every
adaptive rule pays it, not to the gain model. The shape points first to work that is
repeated at every checkpoint and grows with the distances done so far. In the code, that
is the pile selection in `widen` (b), together with the pile scan in `frontier_close` (d).

**What I could not determine without a timed run:**
- How the ~7% splits among (a) to (g). The records keep only per-point means: no
  per-component time, no per-query time, and no per-query stop stage.
- Whether the gap at GIST 0.95 is about 2% or about 8%, since two runs disagree.
- What a forest call costs in the live loop.

Runs that would settle it:
- A staged schedule with no features and no policy, stopping at fixed's L, compared with
  fixed: this isolates (a) to (c).
- The same run with features on: this isolates (d).
- Fixed with `keep_pile = true`.
- Reversed and shuffled pass order on a quiet machine: this isolates (g).
- Per query, BB's time against fixed ef at that query's stop list size. The order property
  makes their expansions identical, so the difference is that query's staged overhead with
  no depth-mix confound.

## Where we are weaker (from this audit)

- Every pareto bracket is 0.43 to 1.81 points wide against a 0.3 guard. Headline speedups
  carry about ±2% of interpolation uncertainty beyond their intervals.
- The intervals miss run-to-run variation, which is at least as large as them. There is no
  paired interval against the best other rule.
- Every staged rule pays about 30 ns per distance in bookkeeping on deep searches. That is
  8% on GIST and up to 12% on NSG and Vamana at high recall.
- The `loaded` step compares at unequal recall, 0.1 to 0.16 points in BB's favour.
- The msmarco1m HNSW records are a capped variant, and records cannot be traced to a
  config.
- The baselines' library check is weak on Apple Silicon (hnswlib has no NEON). Vamana has
  no reference, and the headline view has none.
- MS MARCO's bundle cannot be rebuilt or checked from the repo.

## What this audit did not check

- That the Vamana port matches DiskANN.
- That the tests are strong enough to catch the bugs they name.
- Thread placement on P- vs E-cores during `loaded`.
- Anything that needs running code: no step and no test was run.
