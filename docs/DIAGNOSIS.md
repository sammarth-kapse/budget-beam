# Diagnosis M0: where Budget Beam's gap to the oracle comes from

Task M0 in `docs/PLAN.md`. Read-only: nothing is timed, no cache is written, no policy
or default changes. Every number below comes from a record under
`results/<experiment>/diagnose/` made by `./.venv/bin/python -m budget_beam.cli <config> --steps
diagnose` at commit `35276e4` on a clean tree (records give the commit, config and chip),
or from a committed `pareto` record (cited by path). The four experiments are
`gist1m` (GIST1M, HNSW), `msmarco1m` (MS MARCO 1M, HNSW), `msmarco1m_nsg` and
`msmarco1m_vamana`, all with the default configuration.

**Which queries.** Everything is measured on half A (2,500 test queries), the calibration
half, never on half B, which the headline reports: these numbers decide what to build
next, and decisions taken on B would leak into it (`docs/DECISIONS.md` row 46). Half A
reproduces the pattern of the committed half-B records: Budget Beam's share of the
oracle's saving at 0.95 is 0.25 / 0.57 / 0.57 / 0.60 on half A (GIST, HNSW, NSG, Vamana;
`rules_0.95_budget_beam.json`) against 0.27 / 0.53 / 0.57 / 0.56 on half B
(`results/<exp>/pareto/0.95_budget_beam.json`, `oracle_share_dist`). On half A a plain
search at L = 1024 reaches 0.9899 on NSG and 0.9818 on GIST, so 0.99 cannot be diagnosed
there (on half B NSG reaches 0.9901).

**Units.** Everything here is counted distance computations. Time adds the checkpoint
overhead (staged rules pay it, `one_shot` does not), which this step cannot see.

**Terms.**
- *Oracle*: per query, the checkpoint that maximizes recall minus price times distances,
  priced so that its mean recall is the target (it sees the true recall; it bounds every
  stopping rule on the 19-checkpoint grid).
- *Share of the oracle's saving*: (fixed ef's distances minus the rule's) over (fixed ef's
  minus the oracle's), all at exactly the target mean recall, read as in `pareto`.
- *Early / right / late*: a query stopped before, at or after the oracle's checkpoint,
  with each rule at its cheapest knob reaching the target. A query's *loss* is its
  shortfall in the oracle's objective, in distances (divided by the price). It is never
  negative, and the losses add up to the rule's extra distances over the oracle plus a
  small term for the recall difference (`mismatch_per_query` in the records).
- *Counterfactual rules*: Budget Beam continues while, for some horizon h in (1, 2, 4, 8)
  checkpoints, predicted gain / expected extra work is at least the price, where the
  expected extra work is the distances so far times the training population's average
  multiplier. "True gain" replaces the prediction by the real gain, "own work" replaces
  the expected extra work by the query's own. These rules see the future: they are
  bounds that split the gap, not policies. With the true gain, own work and every
  horizon the rule is the oracle (`tests/test_diagnosis.py`).

## Summary

1. **Almost all of the gap is lost on queries that run past the oracle's stop**: 90 to
   99% of the loss is in "late" queries on every dataset and target from 0.92 to 0.99
   (T1). The rule rarely stops too early (1 to 8% of queries).
2. **Where the horizons do not bind, the gap is the gain prediction, not the work
   estimate.** With the true gain, Budget Beam's own rule captures 0.90 to 0.99 of the
   oracle's saving at 0.92 and 0.95 on every dataset, against 0.25 to 0.68 with the
   prediction (T2). Using each query's own extra work instead of the population average
   adds at most 0.03 with the true gain, and with the predicted gain it is never better
   and up to 0.45 worse (Vamana at 0.92: 0.23 against 0.68; T2).
3. **What the model gets wrong is telling finished queries from unfinished ones.** On MS
   MARCO 28 to 69% of the loss at 0.95 to 0.97 comes from queries the oracle stops at
   the first checkpoint, most of them already exact; the model gives an exact query a
   quarter to a sixth of the predicted gain of an unfinished one at L = 16, and among
   low predictions, where more than 99% of true gains are 0, it predicts 1.7 to 3.1 times
   the true gain (T1, T3).
4. **At 0.98 and above, four horizons are a hard ceiling.** 5.6 to 8.6% of queries find a
   neighbour only after more than 8 checkpoints with no change; with the true gain the
   rule then reaches at most 0.963 / 0.978 / 0.972 / 0.988 recall at any price above 0
   (GIST, HNSW, NSG, Vamana; T7). Above that only price 0 (every query to L = 1024)
   gets further. Budget Beam reaches 0.98 to 0.99 only at a price low enough to run late
   on 78 to 96% of queries, much as `one_shot_staged` does (T1b).
5. **GIST1M's low share is not a low ceiling.** Its oracle saves 2.00x at 0.95, about as
   much as on MS MARCO HNSW and NSG (2.21x, 2.31x), but 93% of its queries are unfinished
   at L = 16, the oracle stops 55% of them at L = 128 or later, and the model hardly uses
   the distance features, whose scale varies across GIST queries (T3, T4).
6. **Vamana's weak spot at 0.92 to 0.95 is a low ceiling.** The oracle saves only 1.11x
   and 1.50x there, because 83 to 95% of queries are best stopped at the first checkpoint;
   Budget Beam captures 0.60 to 0.68 of it, as much as anywhere. A grid that starts below
   16 would raise the ceiling to 1.32x and 1.71x (T5).
7. Ranking (section 5): for the weak spots, M3's lower start (Vamana), a horizon to the
   last checkpoint (0.98 to 0.99, GIST at 0.97 to 0.98) and then M1 are the most
   promising; M2 has a small measured signal on GIST only; M3's coarser grid above 256
   lowers GIST's ceiling and should be dropped.

## 1. Stops against the oracle

**T1.** Budget Beam at its cheapest knob reaching each target on half A
(`stops_<target>_budget_beam.json`; `by_oracle_stop` gives the last column).

| Data | Target | Recall (BB / oracle) | Distances per query (BB / oracle) | Loss per query | Early: queries (share of loss) | Right | Late: queries (share of loss) | Loss on queries the oracle stops at L = 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GIST1M HNSW | 0.95 | 0.9504 / 0.9500 | 5409 / 3085 | 2313 | 6% (7%) | 5% | 89% (93%) | 3% (oracle stops 7% of queries there; BB late on 95% of them) |
| GIST1M HNSW | 0.97 | 0.9700 / 0.9701 | 7632 / 3877 | 3761 | 4% (5%) | 3% | 93% (95%) | 2% (oracle stops 7% of queries there; BB late on 96% of them) |
| GIST1M HNSW | 0.99 | not reachable on half A | | | | | | |
| MS MARCO HNSW | 0.95 | 0.9503 / 0.9500 | 1149 / 750 | 398 | 5% (10%) | 16% | 79% (90%) | 44% (oracle stops 59% of queries there; BB late on 86% of them) |
| MS MARCO HNSW | 0.97 | 0.9700 / 0.9705 | 1741 / 944 | 804 | 4% (8%) | 8% | 88% (92%) | 32% (oracle stops 54% of queries there; BB late on 95% of them) |
| MS MARCO HNSW | 0.99 | 0.9900 / 0.9900 | 4328 / 1489 | 2839 | 2% (4%) | 2% | 96% (96%) | 23% (oracle stops 51% of queries there; BB late on 100% of them) |
| MS MARCO NSG | 0.95 | 0.9501 / 0.9502 | 1192 / 759 | 433 | 4% (9%) | 15% | 81% (91%) | 41% (oracle stops 62% of queries there; BB late on 85% of them) |
| MS MARCO NSG | 0.97 | 0.9701 / 0.9701 | 2036 / 983 | 1054 | 3% (7%) | 7% | 90% (93%) | 28% (oracle stops 58% of queries there; BB late on 92% of them) |
| MS MARCO NSG | 0.99 | not reachable on half A | | | | | | |
| MS MARCO Vamana | 0.95 | 0.9501 / 0.9501 | 1245 / 1036 | 209 | 4% (9%) | 50% | 46% (91%) | 69% (oracle stops 83% of queries there; BB late on 45% of them) |
| MS MARCO Vamana | 0.97 | 0.9700 / 0.9704 | 1738 / 1183 | 558 | 4% (9%) | 26% | 70% (91%) | 51% (oracle stops 75% of queries there; BB late on 70% of them) |
| MS MARCO Vamana | 0.99 | 0.9900 / 0.9900 | 3964 / 1656 | 2308 | 2% (4%) | 7% | 91% (96%) | 35% (oracle stops 69% of queries there; BB late on 93% of them) |

Reading the table:

- Late stops carry 90 to 96% of the loss at these targets (93 to 99% at 0.98; records
  `stops_0.98_*`). Early stops are few (2 to 6% of queries) and cost little each, but a
  rule that stops one query early has to buy that recall back elsewhere at equal mean
  recall, so part of the late loss pays for early mistakes.
- On MS MARCO (all three graphs) the single largest source is queries the oracle stops at
  the first checkpoint (L = 16): 51 to 83% of queries, and Budget Beam runs late on 45 to
  100% of them. They carry 41 to 69% of the loss at 0.95.
- On GIST the oracle stops only 7% of queries at L = 16; the loss sits in deep queries:
  55% of it at 0.95 and 67% at 0.97 comes from queries the oracle stops at L = 128 or
  later (`by_oracle_stop`).
- The loss per query grows with the target (MS MARCO HNSW: 398, 804, 2,839 distances at
  0.95, 0.97, 0.99) while the oracle's own cost grows slowly (750, 944, 1,489).

**T1b.** How the closest rival splits, at a moderate and the high targets
(`stops_<target>_one_shot_staged.json`; the staged one-shot rule stops on the same grid,
so its stops compare directly; `one_shot` itself stops at any list size):

| Data | Target | Loss per query (BB / one_shot_staged) | Late queries (BB / one_shot_staged) | Right (BB / one_shot_staged) |
| --- | --- | --- | --- | --- |
| GIST1M HNSW | 0.95 | 2313 / 2901 | 89% / 83% | 5% / 7% |
| GIST1M HNSW | 0.98 | 6242 / 6835 | 95% / 94% | 5% / 5% |
| MS MARCO HNSW | 0.95 | 398 / 703 | 79% / 52% | 16% / 37% |
| MS MARCO HNSW | 0.98 | 1351 / 1611 | 90% / 92% | 6% / 4% |
| MS MARCO HNSW | 0.99 | 2839 / 3241 | 96% / 97% | 2% / 1% |
| MS MARCO NSG | 0.95 | 433 / 816 | 81% / 50% | 15% / 40% |
| MS MARCO NSG | 0.98 | 1988 / 2159 | 93% / 95% | 5% / 1% |
| MS MARCO Vamana | 0.95 | 209 / 365 | 46% / 24% | 50% / 68% |
| MS MARCO Vamana | 0.98 | 899 / 1321 | 78% / 94% | 19% / 3% |
| MS MARCO Vamana | 0.99 | 2308 / 2727 | 91% / 97% | 7% / 1% |

At 0.95 Budget Beam is late on more queries than `one_shot_staged` but by less, and loses
53 to 57% as much on the three MS MARCO graphs (80% on GIST). At 0.98 and 0.99 the two
converge: both run late on 90 to 97% of queries (Vamana at 0.98: 78% against 94%), and
Budget Beam's loss is 68 to 92% of `one_shot_staged`'s.

## 2. What the gap is made of

**T2.** Share of the oracle's saving for every rule on half A, and for Budget Beam's rule with the
true gain, the query's own extra work, or both (`rules_<target>_<rule>.json`):

| Data | Target | Oracle vs fixed | Budget Beam | BB, own work | BB, true gain | BB, true gain and own work | one_shot | one_shot_staged | recall_target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GIST1M HNSW | 0.92 | 1.81x | 0.28 | 0.27 | 0.93 | 0.94 | 0.02 | -0.01 | -0.03 |
| GIST1M HNSW | 0.95 | 2.00x | 0.25 | 0.25 | 0.90 | 0.90 | 0.06 | 0.06 | 0.07 |
| GIST1M HNSW | 0.97 | 2.39x | 0.30 | 0.28 | 0.51 | 0.51 | 0.18 | 0.18 | 0.22 |
| GIST1M HNSW | 0.98 | 2.71x | 0.21 | 0.21 | 0.05 | 0.05 | 0.15 | 0.13 | 0.17 |
| GIST1M HNSW | 0.99 | not reachable |  |  |  |  |  |  |  |
| MS MARCO HNSW | 0.92 | 1.59x | 0.52 | 0.38 | 0.98 | 0.99 | 0.08 | 0.05 | -0.05 |
| MS MARCO HNSW | 0.95 | 2.21x | 0.57 | 0.50 | 0.98 | 0.98 | 0.25 | 0.23 | 0.07 |
| MS MARCO HNSW | 0.97 | 3.22x | 0.61 | 0.57 | 0.97 | 0.97 | 0.44 | 0.42 | 0.19 |
| MS MARCO HNSW | 0.98 | 4.07x | 0.61 | 0.59 | 0.81 | 0.81 | 0.53 | 0.53 | 0.31 |
| MS MARCO HNSW | 0.99 | 5.95x | 0.61 | 0.60 | 0.23 | 0.23 | 0.57 | 0.56 | 0.47 |
| MS MARCO NSG | 0.92 | 1.64x | 0.53 | 0.41 | 0.98 | 0.99 | 0.09 | 0.06 | -0.11 |
| MS MARCO NSG | 0.95 | 2.31x | 0.57 | 0.47 | 0.97 | 0.98 | 0.21 | 0.18 | -0.03 |
| MS MARCO NSG | 0.97 | 3.72x | 0.61 | 0.58 | 0.93 | 0.93 | 0.50 | 0.49 | 0.30 |
| MS MARCO NSG | 0.98 | 4.64x | 0.55 | 0.54 | 0.48 | 0.48 | 0.52 | 0.52 | 0.36 |
| MS MARCO NSG | 0.99 | not reachable |  |  |  |  |  |  |  |
| MS MARCO Vamana | 0.92 | 1.11x | 0.68 | 0.23 | 0.97 | 1.00 | 0.44 | 0.45 | 0.45 |
| MS MARCO Vamana | 0.95 | 1.50x | 0.60 | 0.44 | 0.99 | 0.99 | 0.28 | 0.30 | 0.26 |
| MS MARCO Vamana | 0.97 | 2.16x | 0.59 | 0.51 | 0.99 | 0.99 | 0.40 | 0.41 | 0.16 |
| MS MARCO Vamana | 0.98 | 2.94x | 0.65 | 0.56 | 0.98 | 0.98 | 0.50 | 0.49 | 0.25 |
| MS MARCO Vamana | 0.99 | 4.76x | 0.63 | 0.58 | 0.74 | 0.74 | 0.56 | 0.56 | 0.37 |

Reading the table:

- **Gain prediction.** With the true gain the rule captures 0.90 to 0.99 at 0.92 and 0.95
  on every dataset, and 0.93 to 0.99 at 0.97 on MS MARCO. So, wherever the horizons do
  not bind, nearly the whole gap between Budget Beam (0.25 to 0.68) and the oracle is the
  prediction of the gain.
- **Work estimate.** With the true gain, swapping in each query's own extra work moves the
  share by at most 0.03. With the predicted gain it never helps and often hurts (MS MARCO
  HNSW at 0.92: 0.38 against 0.52; Vamana at 0.92: 0.23 against 0.68). A likely reason,
  not tested here: the gain model takes the population multiplier as an input, so its
  predictions are fitted to that multiplier, not to a query's own work. The spread of own
  over expected work is wide at small lists (10th to 90th percentile 0.4 to 1.5 at L = 16
  on MS MARCO, 0.19 to 2.02 on GIST; T3), but it does not matter for the decision.
- **Horizons.** Above a ceiling (T7) the true-gain rule cannot reach the target at any
  price above 0, and its cost there is read on a chord to price 0, where every query runs
  to L = 1024. That is why its share falls to 0.05 to 0.81 wherever the target is above
  that ceiling (0.98 and 0.99 on HNSW, 0.98 on NSG, 0.99 on Vamana, 0.97 and 0.98 on GIST):
  there the four horizons, not the prediction, set the limit (section 4).
- The other rules capture far less at 0.92 to 0.95 (at most 0.25 on MS MARCO HNSW and
  NSG; on Vamana 0.30 at 0.95 and 0.45 at 0.92) and close in at 0.98 to 0.99 (`one_shot`
  0.50 to 0.57 against Budget Beam's 0.55 to 0.65 on MS MARCO).

## 3. Predicted against actual gain, and the inputs that matter

**T3.** The gain model against the true gain on every (query, checkpoint, horizon) of half A,
predictions clipped at 0 as the policy clips them (`calibration_horizon_<h>`,
`calibration_stage_<s>`, `calibration_bin_<b>`, `work_stage_<s>` records). "AUC" is the
chance that a query that still gains something within 8 checkpoints gets a higher
prediction (largest over horizons) than one that does not.

| Data | Horizon 1 / 2 / 4 / 8: mean predicted over true | Correlation, h = 1 / 2 / 4 / 8 |
| --- | --- | --- |
| GIST1M HNSW | 1.08 / 1.01 / 1.01 / 1.00 | 0.32 / 0.43 / 0.59 / 0.75 |
| MS MARCO HNSW | 1.14 / 1.00 / 1.00 / 0.96 | 0.31 / 0.43 / 0.57 / 0.71 |
| MS MARCO NSG | 1.21 / 1.01 / 1.00 / 0.98 | 0.29 / 0.41 / 0.55 / 0.69 |
| MS MARCO Vamana | 1.19 / 0.95 / 0.97 / 0.94 | 0.29 / 0.41 / 0.55 / 0.68 |

| Data | Checkpoint (L) | Queries not yet exact | Correlation | AUC (any gain within 8) | Mean prediction, exact queries | Mean prediction, other queries | Mean predicted over true |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GIST1M HNSW | 0 (16) | 93% | 0.65 | 0.84 | 0.0779 | 0.1639 | 1.03 |
| GIST1M HNSW | 4 (40) | 83% | 0.66 | 0.87 | 0.0563 | 0.1407 | 1.01 |
| GIST1M HNSW | 8 (96) | 66% | 0.62 | 0.86 | 0.0409 | 0.1082 | 0.96 |
| GIST1M HNSW | 12 (256) | 39% | 0.51 | 0.82 | 0.0216 | 0.0553 | 0.91 |
| GIST1M HNSW | 16 (640) | 20% | 0.34 | 0.79 | 0.0086 | 0.0194 | 1.10 |
| GIST1M HNSW | 17 (768) | 17% | 0.30 | 0.81 | 0.0065 | 0.0144 | 1.22 |
| MS MARCO HNSW | 0 (16) | 51% | 0.60 | 0.86 | 0.0267 | 0.1105 | 1.00 |
| MS MARCO HNSW | 4 (40) | 33% | 0.62 | 0.91 | 0.0127 | 0.0844 | 1.00 |
| MS MARCO HNSW | 8 (96) | 21% | 0.62 | 0.91 | 0.0086 | 0.0639 | 0.95 |
| MS MARCO HNSW | 12 (256) | 13% | 0.46 | 0.89 | 0.0054 | 0.0369 | 0.90 |
| MS MARCO HNSW | 16 (640) | 7% | 0.29 | 0.88 | 0.0036 | 0.0175 | 1.18 |
| MS MARCO HNSW | 17 (768) | 6% | 0.20 | 0.84 | 0.0031 | 0.0142 | 1.42 |
| MS MARCO NSG | 0 (16) | 46% | 0.62 | 0.89 | 0.0224 | 0.1119 | 1.04 |
| MS MARCO NSG | 4 (40) | 32% | 0.59 | 0.92 | 0.0117 | 0.0870 | 1.00 |
| MS MARCO NSG | 8 (96) | 22% | 0.56 | 0.90 | 0.0088 | 0.0635 | 0.98 |
| MS MARCO NSG | 12 (256) | 15% | 0.46 | 0.91 | 0.0063 | 0.0419 | 0.98 |
| MS MARCO NSG | 16 (640) | 10% | 0.24 | 0.90 | 0.0043 | 0.0222 | 1.45 |
| MS MARCO NSG | 17 (768) | 9% | 0.24 | 0.90 | 0.0035 | 0.0175 | 1.69 |
| MS MARCO Vamana | 0 (16) | 33% | 0.59 | 0.89 | 0.0153 | 0.0885 | 0.98 |
| MS MARCO Vamana | 4 (40) | 20% | 0.58 | 0.92 | 0.0079 | 0.0637 | 1.01 |
| MS MARCO Vamana | 8 (96) | 13% | 0.54 | 0.92 | 0.0051 | 0.0438 | 0.85 |
| MS MARCO Vamana | 12 (256) | 7% | 0.38 | 0.90 | 0.0032 | 0.0211 | 0.89 |
| MS MARCO Vamana | 16 (640) | 4% | 0.23 | 0.84 | 0.0022 | 0.0109 | 1.24 |
| MS MARCO Vamana | 17 (768) | 3% | 0.14 | 0.82 | 0.0019 | 0.0098 | 1.64 |

| Data | Lowest five tenths of predictions: mean predicted -> mean true gain |
| --- | --- |
| GIST1M HNSW | 0.0017 -> 0.0009; 0.0063 -> 0.0045; 0.0145 -> 0.0124; 0.0251 -> 0.0239; 0.0379 -> 0.0368 |
| MS MARCO HNSW | 0.0005 -> 0.0002; 0.0008 -> 0.0003; 0.0010 -> 0.0006; 0.0016 -> 0.0009; 0.0029 -> 0.0028 |
| MS MARCO NSG | 0.0001 -> 0.0001; 0.0007 -> 0.0003; 0.0012 -> 0.0005; 0.0016 -> 0.0007; 0.0031 -> 0.0021 |
| MS MARCO Vamana | 0.0000 -> 0.0001; 0.0002 -> 0.0002; 0.0005 -> 0.0002; 0.0008 -> 0.0003; 0.0012 -> 0.0005 |

| Data | Own extra work over expected, one checkpoint ahead (10th to 90th percentile) at L = 16 / 40 / 128 / 384 |
| --- | --- |
| GIST1M HNSW | 0.19 to 2.02 / 0.41 to 1.55 / 0.82 to 1.16 / 0.90 to 1.10 |
| MS MARCO HNSW | 0.42 to 1.50 / 0.64 to 1.34 / 0.82 to 1.17 / 0.86 to 1.13 |
| MS MARCO NSG | 0.39 to 1.51 / 0.57 to 1.36 / 0.79 to 1.21 / 0.84 to 1.17 |
| MS MARCO Vamana | 0.48 to 1.48 / 0.66 to 1.34 / 0.78 to 1.20 / 0.83 to 1.18 |

Reading the tables:

- **On average the model is calibrated**: mean prediction over mean true gain is 0.94 to
  1.01 at horizons 2 to 8, and within 0.85 to 1.24 at every checkpoint up to L = 512. It
  overpredicts one checkpoint ahead (1.08 to 1.21) and at the last two checkpoints
  (1.10 to 1.69), where true gains are rare.
- **It ranks queries fairly well and separates finished ones poorly.** AUC is 0.82 to
  0.92 up to L = 256. But at L = 16 an exact query, which can gain nothing, gets a mean
  prediction of 0.015 to 0.027 on MS MARCO, a quarter to a sixth of an unfinished query's,
  and 0.078 on GIST, half of an unfinished query's. In the third and fourth tenths of all
  predictions on MS MARCO, where more than 99% of true gains are 0, the prediction is 1.7
  to 3.1 times the true gain (`calibration_bin_2`, `_3`). At the low prices of the high
  targets such rows decide whether a finished query keeps searching.
- **Correlation falls with depth**: from about 0.6 at the first checkpoints to 0.14 to
  0.30 at L = 768. The deep checkpoints are where GIST's oracle stops most queries, and
  where the last neighbours must be found at 0.98 to 0.99.

**T4.** Inputs of the gain model, by permutation importance on half A (the rise in its squared
error when one input is shuffled across rows, `importance_<input>.json`) and by share of
the forest's splits:

| Data | Top five by permutation | Distance features d1, dk, d_mid, dk_over_d1 (sum of permutation) |
| --- | --- | --- |
| GIST1M HNSW | worst_over_dk 0.97 (18%), log_work_mult 0.62 (20%), frontier_close 0.08 (14%), log2_horizon 0.03 (2%), d1 0.02 (8%) | 0.03 |
| MS MARCO HNSW | worst_over_dk 0.39 (13%), d1 0.17 (11%), log_work_mult 0.15 (18%), frontier_close 0.06 (13%), log2_horizon 0.06 (4%) | 0.23 |
| MS MARCO NSG | worst_over_dk 0.24 (11%), log_work_mult 0.23 (18%), d1 0.20 (9%), d_mid 0.11 (12%), first_mean 0.05 (17%) | 0.30 |
| MS MARCO Vamana | worst_over_dk 0.27 (11%), d1 0.15 (9%), d_mid 0.12 (10%), log_work_mult 0.10 (12%), first_mean 0.08 (19%) | 0.29 |

On MS MARCO the model leans on `worst_over_dk` (the beam's worst distance over the k-th),
`d1`, `d_mid` and the work multiplier. On GIST it uses almost only `worst_over_dk` and the
work multiplier: the four distance features together are worth 0.03 there, against 0.23
to 0.30 on MS MARCO. `log2_list` and `d1_drop` get no split on any dataset, `stage` and
`dk_drop` almost none (the checkpoint is also in the work multiplier).

## 4. The three weak spots

### 4.1 GIST1M: about a quarter of the oracle's saving, against more than half on MS MARCO

- **The ceiling is not low.** GIST's oracle saves 1.81x, 2.00x and 2.39x over fixed ef at
  0.92, 0.95 and 0.97, close to MS MARCO HNSW's 1.59x, 2.21x and 3.22x (T2). Budget Beam
  takes 0.28, 0.25 and 0.30 of it.
- **The queries are deep.** 93% of GIST queries are unfinished at L = 16 (33 to 51% on MS
  MARCO; T3), the oracle stops only 7% of them there, and 55% of the loss at 0.95 comes
  from queries the oracle stops at L = 128 or later (T1). That is where the model is
  weakest: correlation 0.51 at L = 256 and 0.30 at L = 768, AUC 0.79 to 0.82 from L = 256
  on (`calibration_stage_*`).
- **The gap is the prediction.** With the true gain the same rule takes 0.93 and 0.90 of
  the oracle's saving at 0.92 and 0.95; the work estimate changes nothing (0.25 with own
  work at 0.95), even though GIST's own work varies most (0.19 to 2.02 times the expected
  one checkpoint ahead at L = 16; T2, T3).
- **The distances do not compare across GIST queries.** GIST is searched on raw vectors
  (`docs/DECISIONS.md` row 23): query norms vary with a coefficient of variation of 0.28
  and the exact k-th distance spans 3.94x from the 10th to the 90th percentile, against
  unit-norm MS MARCO queries and 1.88x (`query_scale.json`). The model gives the distance
  features almost no weight on GIST (0.03 against 0.23 to 0.30; T4), and it separates
  finished from unfinished queries worst there (an exact query's mean prediction at L = 16
  is half an unfinished one's, against a quarter to a sixth on MS MARCO; T3).
- **M2's scale feature carries a small signal there and only there.** Among rows with
  about the same prediction, d1 and dk over their nodes' local scale rank the true gain
  with rho = 0.10 to 0.12 at L = 20 to 96, against 0.03 or less for inputs the model
  already has; on MS MARCO they reach 0.08 at most, within the range the inputs
  themselves show there (up to 0.09 in absolute value; T6).
- **At 0.97 and 0.98 the horizons bind too.** With the true gain the rule reaches at most
  0.963 at any price above 0 (T7), so its share falls to 0.51 at 0.97 and 0.05 at 0.98.
- **M3 as planned would lower GIST's ceiling** (x0.97 to x0.99 at 0.92 to 0.97): its
  coarser checkpoints above 256 remove stops GIST needs. Every list size would raise it
  by x1.07 to x1.09 (T5).

So GIST's gap is the gain prediction on deep, unfinished queries, made harder by
distances that are not on one scale across queries, and at 0.97 to 0.98 also the
horizon ceiling.

### 4.2 Recall 0.98 to 0.99, where one_shot ties or beats Budget Beam

On half B, Budget Beam against the best other rule in distances is 1.00 (GIST 0.98),
0.96 (HNSW 0.99), 1.03 (NSG 0.98), 0.78 (NSG 0.99, `one_shot_staged`) and 1.00 (Vamana
0.99) (`results/<exp>/pareto/vs_rule_<target>_ndist.json`); in time each is 2 to 4% lower
(`vs_rule_<target>_seconds.json`). At 0.98 Budget Beam still leads on HNSW (1.13) and
Vamana (1.17). So the tie is already in the counted work; time makes it slightly worse.
(The intervals at 0.99, and at 0.98 on GIST, are among those F1 found biased.)

- **Four horizons cap the rule.** 5.6 to 8.6% of queries find a neighbour only after more
  than 8 checkpoints with no change, worth 0.008 to 0.015 recall per query (T7). Budget
  Beam's rule, given the true gain, sees no gain at the start of such a plateau and stops;
  at any price above 0 it reaches at most 0.978 (HNSW), 0.972 (NSG) and 0.988 (Vamana).
  The real Budget Beam gets past this only because its predictions are rarely exactly 0,
  so at the price that reaches 0.98 to 0.99 it runs late on 78 to 96% of queries (T1,
  T1b): close to one list size for everyone, with a few early exits, which is also what
  `one_shot` delivers with a single prediction.
- **`one_shot` is built for this regime.** Its label is the first list size with perfect
  recall (`model/train.py: needed_log2_list`), so it aims at the last neighbour directly
  and is not limited by any horizon.
- **The deep predictions are the weakest.** Correlation falls to 0.14 to 0.30 at L = 768,
  the last two checkpoints are overpredicted 1.10 to 1.69 times, and rows with no gain
  get 1.7 to 3.1 times their true gain on MS MARCO (T3). At the very low prices of these
  targets those rows keep finished queries searching: at 0.99 on HNSW, 23% of the loss is
  on queries the oracle stops at L = 16, and Budget Beam runs late on all of them (T1).
- **Time.** At 0.99 Budget Beam makes 15.8 (HNSW), 21.1 (NSG) and 10.7 (Vamana) model
  calls per query and pays every checkpoint (`results/<exp>/pareto/0.99_budget_beam.json`,
  `model_calls_mean_at_target`); `one_shot` makes one and finishes in a plain stage.
- On half A Budget Beam still keeps a small lead in distances at 0.99 (0.61 against
  `one_shot`'s 0.57 on HNSW, 0.63 against 0.56 on Vamana; T2). The halves disagree by more
  than at lower targets, which fits a target at the very end of every curve.

### 4.3 Vamana at 0.92 to 0.95

- **The ceiling is low.** The oracle saves 1.11x at 0.92 and 1.50x at 0.95 (T2), because
  the first checkpoint already reaches about 0.92 (0.917 on half B) and the oracle stops
  95% and 83% of queries there (`stops_<target>_budget_beam.json`, `by_oracle_stop`).
- **Budget Beam captures as much of it as anywhere**: 0.68 and 0.60 (one_shot 0.44 and
  0.28). With the true gain the rule takes 0.97 and 0.99, so prediction still costs about
  0.3 to 0.4 of a small saving. 69% of the loss at 0.95 is on queries the oracle stops at
  L = 16, and Budget Beam runs late on 45% of them (T1).
- **Only an earlier first checkpoint raises the ceiling.** A grid that starts at L = 10
  (M3's lower part) raises the oracle to 1.32x and 1.71x, x1.19 and x1.14 (T5), the
  largest grid effect on any dataset, and it would also put 0.90 and 0.92 in reach of the
  staged rules (out of range today). Budget Beam's share of that larger ceiling, with its
  present model, falls to 0.28 and 0.48 (T5): the gain comes only if the rule learns to
  stop that early.
- M2's feature shows no signal on Vamana (T6).

### Tables for section 4

**T5.** The oracle on other checkpoint grids, from the list curves (`grid_<target>_<grid>.json`).

| Data | Target | Oracle vs fixed, current grid | M3 grid (10 to 32 in steps of 2, coarser above 256) | Every list size from 10 | BB's share of the oracle: current / M3 / every size |
| --- | --- | --- | --- | --- | --- |
| GIST1M HNSW | 0.92 | 1.81x | 1.79x (x0.992) | 1.94x (x1.073) | 0.28 / 0.28 / 0.26 |
| GIST1M HNSW | 0.95 | 2.00x | 1.96x (x0.980) | 2.16x (x1.081) | 0.25 / 0.26 / 0.24 |
| GIST1M HNSW | 0.97 | 2.39x | 2.32x (x0.971) | 2.60x (x1.086) | 0.30 / 0.31 / 0.29 |
| GIST1M HNSW | 0.99 | not reachable | | | |
| MS MARCO HNSW | 0.92 | 1.59x | 1.72x (x1.085) | 1.73x (x1.092) | 0.52 / 0.46 / 0.45 |
| MS MARCO HNSW | 0.95 | 2.21x | 2.34x (x1.058) | 2.39x (x1.079) | 0.57 / 0.54 / 0.53 |
| MS MARCO HNSW | 0.97 | 3.22x | 3.34x (x1.038) | 3.47x (x1.080) | 0.61 / 0.60 / 0.59 |
| MS MARCO HNSW | 0.99 | 5.95x | 5.97x (x1.004) | 6.48x (x1.090) | 0.61 / 0.61 / 0.60 |
| MS MARCO NSG | 0.92 | 1.64x | 1.79x (x1.089) | 1.80x (x1.097) | 0.53 / 0.47 / 0.47 |
| MS MARCO NSG | 0.95 | 2.31x | 2.45x (x1.060) | 2.51x (x1.083) | 0.57 / 0.54 / 0.54 |
| MS MARCO NSG | 0.97 | 3.72x | 3.86x (x1.037) | 4.03x (x1.082) | 0.61 / 0.60 / 0.59 |
| MS MARCO NSG | 0.99 | not reachable | | | |
| MS MARCO Vamana | 0.92 | 1.11x | 1.32x (x1.186) | 1.32x (x1.187) | 0.68 / 0.28 / 0.28 |
| MS MARCO Vamana | 0.95 | 1.50x | 1.71x (x1.142) | 1.72x (x1.147) | 0.60 / 0.48 / 0.48 |
| MS MARCO Vamana | 0.97 | 2.16x | 2.40x (x1.110) | 2.42x (x1.123) | 0.59 / 0.55 / 0.54 |
| MS MARCO Vamana | 0.99 | 4.76x | 5.06x (x1.064) | 5.28x (x1.109) | 0.63 / 0.62 / 0.61 |

**T6.** M2's scale feature: rank correlation with the true gain (horizon 8) among rows with about the same prediction, in 20 equal-count bins of the prediction (`scale_<checkpoints>.json`).

| Data | Checkpoints | d1 / scale | dk / scale | d1 (input) | dk_over_d1 (input) | worst_over_dk (input) |
| --- | --- | --- | --- | --- | --- | --- |
| GIST1M HNSW | 0-0 | 0.049 | 0.065 | 0.008 | 0.004 | -0.028 |
| GIST1M HNSW | 1-3 | 0.101 | 0.103 | 0.033 | -0.017 | -0.012 |
| GIST1M HNSW | 4-8 | 0.100 | 0.117 | 0.028 | -0.033 | 0.028 |
| GIST1M HNSW | 9-17 | 0.033 | 0.069 | 0.022 | 0.037 | -0.062 |
| MS MARCO HNSW | 0-0 | 0.017 | 0.039 | 0.004 | 0.010 | -0.006 |
| MS MARCO HNSW | 1-3 | -0.005 | 0.032 | -0.013 | 0.036 | -0.033 |
| MS MARCO HNSW | 4-8 | 0.007 | 0.043 | -0.013 | 0.020 | -0.071 |
| MS MARCO HNSW | 9-17 | 0.003 | 0.031 | 0.001 | 0.015 | -0.090 |
| MS MARCO NSG | 0-0 | 0.057 | 0.041 | 0.050 | -0.033 | -0.045 |
| MS MARCO NSG | 1-3 | 0.035 | 0.048 | 0.035 | -0.013 | -0.030 |
| MS MARCO NSG | 4-8 | 0.010 | 0.049 | -0.008 | 0.011 | -0.065 |
| MS MARCO NSG | 9-17 | -0.024 | 0.023 | -0.018 | 0.031 | -0.090 |
| MS MARCO Vamana | 0-0 | 0.015 | 0.075 | 0.031 | 0.013 | -0.000 |
| MS MARCO Vamana | 1-3 | -0.017 | 0.049 | 0.002 | 0.028 | -0.008 |
| MS MARCO Vamana | 4-8 | -0.008 | 0.010 | 0.005 | 0.015 | -0.032 |
| MS MARCO Vamana | 9-17 | -0.024 | 0.047 | -0.012 | 0.043 | -0.060 |

**T7.** Recall found only after more than 8 checkpoints with no change (`plateau.json`).

| Data | Queries | Recall per query | Recall at L = 1024 | Highest recall of BB's rule with the true gain at any price above 0 |
| --- | --- | --- | --- | --- |
| GIST1M HNSW | 8.0% | 0.0108 | 0.9818 | 0.9632 |
| MS MARCO HNSW | 8.0% | 0.0117 | 0.9940 | 0.9780 |
| MS MARCO NSG | 8.6% | 0.0147 | 0.9899 | 0.9719 |
| MS MARCO Vamana | 5.6% | 0.0079 | 0.9972 | 0.9878 |

## 5. Ranking by expected gain on the weak spots

"What it could buy" is the measured ceiling change or bound, not a prediction of the
realized gain; none of these was implemented. "Same share" means Budget Beam keeps its
present share of a larger oracle (computed from `rules_*` and `grid_*` records).

| Rank | Change | Weak spot | Evidence (half A) | What it could buy | Cost and risk |
| --- | --- | --- | --- | --- | --- |
| 1 | **M3, lower part only**: checkpoints from L = 10, every 2 up to 32 | Vamana 0.92 to 0.95 (also MS MARCO 0.92 to 0.95, a little) | Oracle x1.19 / x1.14 on Vamana at 0.92 / 0.95, x1.06 to x1.09 on HNSW and NSG; staged rules reach 0.90 and 0.92 on Vamana (T5) | Same share: Vamana 1.07x -> 1.20x at 0.92, 1.25x -> 1.33x at 0.95; MS MARCO HNSW and NSG +2 to 3% at 0.92 to 0.95; nothing on GIST | Every trace cache is rebuilt (new grid); more checkpoints on the shallow queries that are the majority, so more model calls per query in time; `one_shot` can start at L = 10 too, so the gap to the best other rule may not grow |
| 2 | **A horizon to the last checkpoint** (not in the plan) | 0.98 to 0.99 everywhere; GIST 0.97 to 0.98 | With the true gain, four horizons cap recall at 0.963 to 0.988 above price 0 (T7); with every horizon the rule is the oracle (`tests/test_diagnosis.py`); predictions are best at the longest horizon (correlation 0.68 to 0.75 at h = 8; T3) | Removes the structural ceiling; how much of it Budget Beam turns into savings depends on how well the gain to the end is predicted, which is not measured here | Retrain the gain model with one more horizon, no re-trace; up to one more forest call when a query stops (5 instead of 4) |
| 3 | **M1**, oracle imitation | Same as rank 2; possibly the separation of finished queries | Its label sees the whole future, so it is not capped by horizons (T7). Its other ingredient, each query's own future work, is worth nothing here: own work never helps the predicted rule and adds at most 0.03 to the true-gain rule (T2). It uses the same 21 features, so whether a classifier separates finished queries better than the regression is open | Up to the oracle in principle; in practice rank 2's gain plus an unknown change in prediction quality | New labels over about 12 prices, a model with the price as an input; more training cost and a new decision path in C++ |
| 4 | **Recalibrate low predictions** per checkpoint (not in the plan) | MS MARCO and Vamana at every target, most at 0.98 to 0.99 | Among low predictions, where more than 99% of true gains are 0, the model predicts 1.7 to 3.1 times the true gain (T3); 28 to 69% of the loss at 0.95 to 0.97 is on queries the oracle stops at L = 16 (T1) | Not measured; aimed at the largest single loss on MS MARCO | Cheap (a monotone map per checkpoint fitted on the training traces, folded into the forest's leaves, so the C++ path stays one); it must be fitted on the training traces only, never on half A or B |
| 5 | **M2**, local-scale feature | GIST only | Conditional rho 0.10 to 0.12 on GIST at L = 20 to 96, against 0.03 or less for existing inputs; at most 0.08 on MS MARCO, within the inputs' own range there (T6) | Small, and on GIST only | A per-node scale array (4 MB at 1M nodes), two features in `FeatureExtractor`, every trace rebuilt |
| 6 | **M3, coarser part above 256** | none | Lowers GIST's ceiling x0.97 to x0.99 at 0.92 to 0.97; no gain elsewhere (T5) | Negative on GIST | Drop it. GIST would rather have finer steps above 256 (every list size: x1.07 to x1.09) |

Two choices follow from the table. To test the 0.98 to 0.99 explanation cheaply, rank 2
needs only retraining, and its offline replay on half A (not B) would show whether the
ceiling was the limit before anything is timed. M1 is worth building only if rank 2
leaves a gap, since the part of M1 this diagnosis can measure (own work) buys nothing.

## Where this diagnosis is weaker

- Counted distances only. Time adds the checkpoint overhead, which grows with the number
  of checkpoints (rank 1) and of model calls (ranks 2 and 3).
- Half A only (2,500 queries), one model size (30 trees, 15 leaves), one training seed. No
  interval is given for any number here; differences of a few hundredths are within noise
  (half A and half B differ by up to 0.04 in Budget Beam's share at 0.95, and by more at
  0.99).
- The counterfactual rules see the future. They split the gap but say nothing about how
  well any trainable model could do; in particular M1's and rank 2's realized gains are
  unknown.
- "Early, right, late" compares each rule with the oracle at its own cheapest knob
  reaching the target, so the two recalls differ slightly (`mismatch_per_query`).
- The M3 grid tested is one shape (`experiments/diagnose.py: m3_grid`); the oracle on it
  is exact (list curves), but a staged search on it would pay more checkpoints.
- The scale test is a rank correlation within bins of the prediction. A small value does
  not prove a feature useless to a refitted model, and inputs the model already has show
  up to 0.09 in absolute value from leftover variation within bins.
- 0.99 cannot be diagnosed on half A for NSG and GIST (L = 1024 stays below it).
- The GIST explanation (distances not on one scale) is consistent with T3, T4 and T6
  and with `query_scale.json`, but no experiment here normalizes GIST to test it.

## Reproduce

```
./.venv/bin/python -m budget_beam.cli configs/<experiment>.yaml --steps diagnose
```

for `gist1m`, `msmarco1m`, `msmarco1m_nsg` and `msmarco1m_vamana`, with the caches in
`$BUDGET_BEAM_DATA`. It takes about a minute per experiment, times nothing and writes
only `results/<experiment>/diagnose/`.
