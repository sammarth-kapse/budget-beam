# Budget Beam: working notes for agents

For UI tasks, read `docs/UI_CONTEXT.md` and `docs/UI_HANDOFF.md`. Update the handoff with changes, verification and remaining work.

Read `docs/SCOPE.md` (what we claim) and `docs/DESIGN.md` (how it is built) first.

## Commands

Run from the repository root. If the package is not installed in editable mode, prefix direct `budget_beam` module commands with `PYTHONPATH=python`.

- `make build`: compile the C++ core into `python/budget_beam/_core*.so`
- `build/compile_commands.json` (for clangd) is written by `make build`; it changes no
  compile or link flag (the core library builds byte-identical)
- `make test`: run the test suite (needs a build)
- `make test-app`: the demo and app server tests (`demo/tests`, `app/tests`; synthetic data)
- `make smoke`: full pipeline on synthetic data
- `./.venv/bin/python -m budget_beam.cli <config.yaml> --steps offline timed pareto loaded model_size`
  (also `disk`, `cost`, `tail`, `jump`, `diagnose`: M0, and `variants`: V2a; the last two
  read half A only and time nothing; `tuned_pareto` and `tuned_disk`: V3, the labelled
  tuned rows grid10 and cap256 beside every default row, records in
  `results/<exp>/tuned/`; `tuned_pairs` and `tuned_caps`: T1, time nothing, v1 against
  each tuned one-shot from the saved tuned timings in `tuned/pairs/`, and the cap chosen
  per target on half A among 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512, 768 and
  none (T1c, DECISIONS 56), counted, in `tuned/caps/`; `tuned_caps_timed --caps 48 64 128`:
  T2, times fixed, v1, one_shot, one_shot_cap256 and one_shot at each given cap, which
  must be one_shot's chosen cap in a committed `tuned/caps/choice_<target>_one_shot.json`
  (else it refuses and writes nothing), records in `tuned/caps_timed/` only, DECISIONS 57;
  `tuned_caps_timed --caps 48 64 128 --best`: T2b, also times one_shot_best, the rule of the
  committed `tuned/best/choice_<t>_one_shot_best.json` at 0.90 to 0.97 (default grid only; at32 /
  at48 reported "not timed (grid <name>)"), refitted by T1d's code, same records folder,
  DECISIONS 62; `--plan-only` prints the plan and run-time estimate and writes nothing;
  `ablate`: E8, v1 with one thing
  changed per row, half A only, counted, times nothing, records in `results/<exp>/ablate/`,
  `docs/ABLATIONS.md`; `ablate --ablate-rows v1`: task EB2, v1's
  records alone on an experiment with none (refused where any exist), so the filter runs
  below can follow, DECISIONS 73; `ablate --ablate-rows bb_exact bb_done price_need_m50 price_need_p50
  depth`: IMP-A, writes only those rows and `ablate/depth/`, v1 read and checked against
  its committed records, DECISIONS 58; `ablate --ablate-rows mem_first mem_first_h1
  need_feat need_feat_h1 mem_need mem_need_h1 profile profile_h1 cohesion cohesion_h1
  one_shot_profile one_shot_cap256_profile one_shot_cohesion one_shot_cap256_cohesion
  p_final_w1 p_final_w8`: task IMP-B, new inputs written into the change columns (family
  signal, each with `vs_no_change`; the zero-column row must equal the committed no_change
  records, `ablate/checks/signal_zero_match.json`) and the p_final classifier rows (family
  final), half A, counted, DECISIONS 63; `ablate --ablate-rows frontier_plus
  frontier_plus_h1 one_shot_frontier_plus one_shot_cap256_frontier_plus`: task IMP-C2, the
  seven frontier values of `bb/frontier_ext.h` in the change columns (family signal, IMP-B's
  mechanism and thresholds), from a separate trace of the training queries and half A
  (`_core.trace(..., ext=True)`) cached as `ablate/traces_ext_*.npz` and checked bit for bit
  against the default traces, DECISIONS 64; `ablate --ablate-rows label_final label_r90
  label_cens1024 label_oracle95 label_oracle97 q50 q70 m200x31 at32 at48 boot1 ... boot5
  one_shot_boot1 ... one_shot_boot5 rival_choice boot_spread` (spelled out, no `...`):
  task R1 of Nov 17, stronger one-shot rivals, records in `ablate/rival/`, reads the
  committed `tuned/caps/choice_*_one_shot.json`, DECISIONS 59; `tuned_best`: T1d, R1's
  rival_choice (row, cap) per target read from its committed record, refitted by R1's code,
  checked against its half-A distances, then read once on half B, counted, against v1 and
  one_shot at its tuned_caps cap, records in `tuned/best/` only; a second run on an
  experiment is refused without `--again`, DECISIONS 61)
- `PYTHONPATH=python ./.venv/bin/python scripts/subset_bundle.py msmarco1m 250000 --name msmarco250k`
  (and 500000 / msmarco500k): E3's nested corpus-size subsets (`docs/DATA.md`)
- `PYTHONPATH=python ./.venv/bin/python scripts/embed_msmarco.py --model bge-base --name msmarco1m_bgebase --device mps`
  (and `--model bge-large --name msmarco1m_bgelarge`; `--probe [N]` times N passages, default
  2,000, and writes nothing): task EB1, msmarco1m's rows embedded with a larger model; another
  model needs a `--name` other than msmarco1m, the query and passage row checks against
  msmarco1m_fresh.json and msmarco1m must pass before any full embedding, shards are stamped,
  and no bundle is overwritten (any model); configs `msmarco1m_bgebase{,_nsg,_vamana}.yaml` and
  `msmarco1m_bgelarge{,_nsg,_vamana}.yaml` (`docs/DATA.md`, DECISIONS 71)
- `PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py <exp>`: reprint the `ablate` tables
  from the records; `--verdicts` (no experiment): IMP-B's PASS-A / EFFECT / DROP per signal
  and final row from the four experiments' records (`docs/ABLATIONS.md`)
- `./.venv/bin/python -m budget_beam.cli configs/msmarco1m_k1.yaml --steps offline` (also `_k100`,
  `gist1m_k1`, `gist1m_k100`): task K, k = 1 and 100 on the k = 10 experiment's graph
  (`graph_from`, read-only); the first run computes exact ground truth at that k into
  `$BUDGET_BEAM_DATA/<bundle>_gt_k<k>.npz` (DECISIONS 54, 55)
- `./.venv/bin/python -m budget_beam.cli configs/gist1m_faissgraph.yaml --steps offline counted`: task G,
  Budget Beam on the authors' own Faiss HNSW graph of GIST1M (`graph_import`, read-only from
  `$BUDGET_BEAM_DATA/gist1m/baselines/hnsw_M16_efC200.index`, which the gist1m `baselines`
  step builds; DECISIONS 60); `counted` times nothing, checks our plain search against the
  authors' saved plain HNSW runs, and writes `results/<exp>/counted/` (any experiment)
- `./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps overhead` (also gist1m; add
  `--provisional` on a machine that is not quiet): task IMP-O, where v1's extra time per
  distance goes, timed on half B at v1's committed `timed` knobs (0.95, 0.97, never
  retuned): arms plain, resume, features and v1 that end every query at v1's stop list
  size with the same distances and top-k (checked), plus plain_pile, v1_timed_path and
  one_shot; paired parts per subset in `results/<exp>/overhead/` only, DECISIONS 65
- `PYTHONPATH=python ./.venv/bin/python scripts/fresh_msmarco_queries.py --device mps`: task F, 10,000
  fresh MS MARCO queries (`$BUDGET_BEAM_DATA/msmarco1m_fresh.npz` / `.json`, written once):
  rebuilds the bundle's query rows as `embed_msmarco.py` drew them, re-embeds them and stops
  below 99% of rows at cosine >= 0.9999 (the recipe check), then draws the pool with
  default_rng(1), never a bundle query's text (`docs/DATA.md`, DECISIONS 66)
- `./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps holdout` (also `_nsg`, `_vamana`,
  and `gist1m` on `gist1m_official`, task O):
  task F, the holdout file named by the config's `holdout: {name: ...}` (never in records'
  config) read once with the graph, models, half-A knobs and committed rivals frozen,
  counted; records in `results/<exp>/holdout/<name>/`, holdout traces in
  `$BUDGET_BEAM_DATA/<exp>/holdout/`; a second run is refused without `--again`
- `PYTHONPATH=python ./.venv/bin/python scripts/gist1m_official_queries.py`: task O, GIST1M's official
  queries as the holdout file `gist1m_official` (`$BUDGET_BEAM_DATA/gist1m_official.npz` /
  `.json`, written once): base checked row for row, official queries equal to a bundle
  train or test query dropped and counted, exact top-10 checked against the official
  ground truth (`docs/DATA.md`, DECISIONS 67); `configs/gist1m.yaml` names it for `holdout`
- `./.venv/bin/python -m budget_beam.cli configs/msmarco1m_k100.yaml --steps censored` (any experiment):
  task K-cens, one_shot's censored need labels from the cached `traces_train.npz` only
  (builds nothing, refuses without them), `results/<exp>/censored/one_shot_label.json`,
  DECISIONS 68
- `PYTHONPATH=python ./.venv/bin/python -m demo.realload_record --exp msmarco1m --run 20261121-104315`
  (and gist1m 20261121-121844): task R1 of Nov 22, a real-load run's run.json copied into
  `results/<exp>/realload/` with a table.txt; refuses if the folder exists (DECISIONS 70)
- `./.venv/bin/python -m budget_beam.ssd`: measure one uncached 4 KB SSD read (needed by the `disk` step)
- `./.venv/bin/python -m budget_beam.ssd_nodes configs/msmarco1m_vamana_ssd.yaml`: task K1-a, writes
  `$BUDGET_BEAM_DATA/msmarco1m_vamana_ssd/nodes.bin` once (one record per node in whole 4 KB
  blocks, F_NOCACHE, checked record by record; 3.81 GiB; refuses to overwrite; `docs/DATA.md`)
- `./.venv/bin/python -m budget_beam.cli configs/msmarco1m_vamana_ssd.yaml --steps pareto` (also
  `tuned_caps_timed --caps 48 128` and `timed`; `--plan-only` for pareto and tuned_caps_timed):
  task K1-a (`storage: ssd`, DECISIONS 69), msmarco1m_vamana's graph, traces, models and half-A
  knobs (`graph_from`, read-only, traces checked bit for bit) timed with every expansion
  reading its node's record from the SSD, uncached, inside the timed region; tuned_caps_timed
  reads msmarco1m_vamana's committed `tuned/caps/choice_*` records; then `--steps disk_check`
  (counted, times nothing): measured ms over msmarco1m_vamana's committed modelled `disk`
  records at each target, `results/msmarco1m_vamana_ssd/disk_check/`; any other step is
  refused under `storage: ssd`
- `caffeinate -i env PYTHONPATH=python ./.venv/bin/python -m demo.realload --exp msmarco1m` (also
  gist1m; `--plan-only` writes nothing): the app's real-load test, concurrent searches on this
  laptop's engine (open loop at 0.5 to 1.8 of fixed ef's capacity, closed loop 1 to 28 users),
  knobs from half A matched to fixed ef's recall on the served test queries, every run checked
  against the replay; writes `$BUDGET_BEAM_DATA/app/loadtest/<exp>/<run_id>/`, never
  `results/`; not a committed record (`demo/README.md`, "Real load")
- `scripts/build_baselines.sh`: build the authors' DARTH and LAET at the pinned commits
  (`baselines/pins.env`) into `$BUDGET_BEAM_EXTERNAL` (default `$BUDGET_BEAM_DATA/external`);
  needed by the `baselines` step (B1, B2, B3, `docs/BASELINES.md`), which loads only the
  bundle; `--rows` picks its rows (darth, laet, darth_plus, darth_ef1024,
  darth_plus_ef1024, laet_ef1024; default all), `--memory-gb` its memory budget
- `./.venv/bin/python -m budget_beam.microbench <config.yaml>`: us per distance, single thread, for fixed
  ef, staged bookkeeping and the library references (a tuning guide: prints only, never
  writes to `results/`)
- Data and caches live in `$BUDGET_BEAM_DATA` (default `./data`), never in git.

## Invariants (change only with a `docs/DECISIONS.md` entry)
- One decision code path. Policies decide in C++ (`cpp/src/policy.cpp`). Python never
  re-implements a decision; it thresholds scores the C++ policy produced.
- One feature code path. `FeatureExtractor` is used for traces and for serving.
- Distances are squared L2. Text embeddings are unit length, so this equals `2 - 2 cos`.
- Recall is tie-aware recall@k against exact ground truth (`metrics.py`).
- Knobs are calibrated on half A of the test queries with the inner-margin procedure
  (`calibrate.py`) and reported on half B. Never tune on B. Two stated uses of B
  (DECISIONS 24, 29): pareto/disk place near-target ladder points by B's recall
  (sampling only, every policy alike), and `loaded` may lower Budget Beam's price
  (never raise it) to match fixed ef's recall on the served requests.
- The fixed-ef baseline is tuned on a fine grid of list sizes (in pareto and disk: the
  two integer list sizes on each side of every target, DECISIONS 40) and checked
  against the graph libraries' own searches (hnswlib and Faiss HNSW for HNSW, Faiss
  for NSG; none runs on macOS for Vamana), timed in the same passes. Do not weaken it.
- Pareto and disk read curves at 0.90, 0.92, 0.95, 0.97, 0.98, 0.99 (`curve_targets`);
  every other step uses `targets` (0.95, 0.97). Brackets: a point within 0.3 recall
  points on each side of every target, or the step fails; a target outside a policy's
  knob range (out of range) or between two candidate knobs already more than 0.3 apart
  (knob limit) is reported instead (DECISIONS 34). Timing: 5 passes,
  rotated order, intervals over passes and queries. Intervals never drop a
  bootstrap draw that misses the target and always hold their estimate; ladders
  reach 1 point past the end targets where the knobs allow (DECISIONS 45).
- Overhead (feature and policy time) comes from a separate instrumented pass
  (`cpp/src/probed_query.cpp`); never put clocks or counters in the timed loop.
- Train, half A and half B queries are disjoint by content (checked at bundle load).
- Every reported number comes from a JSON record under `results/`; records carry the
  resolved config (less the `holdout` key, which the holdout records name themselves,
  DECISIONS 66), commit, dirty flag and chip.

## Tests that must keep passing
- expansion order is independent of list size
- a resumed search equals a fresh search at the same list size
- the live loop stops exactly where the offline replay says, for every policy
- the flattened forest equals the trained model's predictions
- list curves equal fresh searches at every list size, on every graph kind
- every interval in every record holds its estimate (`tests/test_intervals.py`,
  `estimates_outside` in the step tests)
- the instrumented pass stops where the timed pass does, with the same work and model
  calls, for every policy and graph kind
- distances and whole staged traces are bit-identical to the kernel that built the Nov 15
  caches (`tests/test_kernel.py`, NEON builds); a change that breaks this invalidates
  every graph, trace and model cache and needs a `docs/DECISIONS.md` entry

## Conventions
- C++: Google style, headers in `cpp/include/bb`, one class per header, no file over ~250 lines.
- Python: type hints, small modules, docstrings say why, not what.
- Keep comments short and factual. No commented-out code.
- Timing claims need a quiet machine, `reps >= 3`, and the chip recorded (records do this).

## Known gaps
- The committed records of the default configuration (`offline`, `timed`, `loaded`,
  `cost` on gist1m, msmarco1m, msmarco1m_nsg and msmarco1m_vamana) were made at
  `cedd3e7` (K1, with A2a, A2b and R1) and committed in `047b8d3` (quiet run 2, Nov 15);
  `pareto` and `disk` at `282d174`, after F1 (DECISIONS 45), committed in `9a4cc28`
  (quiet run 3); `diagnose` at `35276e4`. `model_size`, `tail` and `jump` were not
  rerun after K1: their only records (`results/msmarco1m_cap256_oldkernel/`,
  `results/msmarco200k/`) come from older kernels and configurations.
- `scripts/embed_msmarco.py`: `msmarco1m.json` names its recipe (the user's facts of Nov 18);
  `fresh_msmarco_queries.py`'s recipe check (at f24b2bb) found every bundle query row
  reproduced by it (cosine >= 0.9999, float16-exact).
- Task F (DECISIONS 66): `msmarco1m_fresh` was written at f24b2bb (recipe check passed on
  all 25,000 rows) and the `holdout` step ran once on msmarco1m, msmarco1m_nsg and
  msmarco1m_vamana (committed in fa52231, f53688b and 6af67e7). Task O (DECISIONS 67):
  `gist1m_official` written at ba8c332 (999 of 1,000 official queries; row 36 equals a train
  query and is dropped; top-10 ids match the official ground truth on 99.2%, tie-aware
  recall 1.0); the `holdout` step ran once on gist1m (made at 9b0c021, committed in 31bc24c),
  where one_shot_best is read at 0.90 and 0.92 only (the committed rules at 0.95 to 0.98 use
  the at48 grid). Budget Beam over fixed ef there in distances: 1.10x to 1.18x at 0.90 to 0.98
  (out of range at 0.99); over one_shot 1.10x to 1.12x at 0.90 to 0.97 and a tie at 0.98
  (1.05x [1.00, 1.10]); over one_shot at its tuned cap 1.05x to 1.08x at 0.90 to 0.97, a tie
  at 0.98; over one_shot_best ties at 0.90 and 0.92 (1.00x, 1.01x). No official query has a
  training query at cosine >= 0.98, so the "far" subset is all 999.
- GIST1M was re-imported on Nov 15 with repeated learn vectors dropped (DECISIONS 43;
  `gist1m.json` in the data directory); the import matched the official ground truth
  on 100 queries and the bundle passes the content check. Reading an `.fvecs` export
  back against its bundle is tested on synthetic data only.
- Vamana (our port of the DiskANN builder) is not checked against the authors' code.
- The V2a variants (`variants` step, DECISIONS 47, `docs/V2.md`) are measured offline
  on half A only; none has been timed or read on half B.
- The `baselines` step (official DARTH and LAET, DECISIONS 48) has records for
  msmarco1m (made at `51db7b8`, committed in `cc2dffc`) and gist1m (made at `cc2dffc`,
  committed in `5bc4ecb`), quiet run 4; their code searches HNSW only, so not NSG or
  Vamana.
- The V3 tuned steps (`tuned_pareto`, `tuned_disk`, DECISIONS 49) have records from
  quiet run 5 (Nov 16), made at 9a60226 (msmarco1m), 5273e9b (msmarco1m_nsg), 9bceeb5
  (msmarco1m_vamana) and 7c18039 (gist1m), which differ only in committed results, and
  committed in 5273e9b, 9bceeb5, 7c18039 and 32222f5 (`results/<exp>/tuned/pareto/`,
  `tuned/disk/`). p99 over fixed ef's (`p99_vs_fixed`): cap256 changes v1's only where
  the cap binds; it brings p99 within 1.5x at 0.97 on MS MARCO HNSW (1.48x [1.29, 1.65],
  v1 2.08x) and NSG (1.23x [1.06, 1.44], v1 2.39x) and at 0.99 on Vamana (1.08x, no
  interval; v1 3.34x), not at 0.95 on HNSW (1.87x) and NSG (1.79x) or at 0.97 and 0.98
  on Vamana (1.62x, 1.80x); it is out of range at 0.98 and 0.99 on HNSW and NSG and at
  0.95 to 0.99 on GIST1M. one_shot_cap256 is a stronger rival than one_shot: v1's time
  margin (rival's ms / v1's at the target, point estimates) falls from 1.21x to 1.09x at
  0.95 and from 1.16x to 1.03x at 0.97 on HNSW, from 1.23x to 1.12x and 1.16x to 1.02x
  on NSG, and from 1.09x to 1.06x at 0.97 on Vamana (unchanged at 0.95). grid10 helps
  only on Vamana at low targets (in range at 0.90 where v1 is not, 1.08x over v1 at 0.92
  with no interval); elsewhere it ties v1, loses in time or has no interval. Paired
  intervals of v1 against one_shot_cap256 come from `tuned_pairs`.
- The T1 step `tuned_pairs` (DECISIONS 51) has records from Nov 16 (it times nothing),
  made at ed805d8 (msmarco1m), f5998b3 (msmarco1m_nsg), fcc5671 (msmarco1m_vamana) and
  d2b2237 (gist1m) and committed in f5998b3, fcc5671, d2b2237 and a00d639. v1 over
  one_shot_cap256, paired, in time
  (`tuned/pairs/pareto/v1_vs_one_shot_cap256_*_seconds`) at 0.95 / 0.97: 1.09x
  [1.05, 1.14] / tie 1.03x [0.99, 1.11] on MS MARCO HNSW, 1.11x [1.07, 1.17] / tie 1.02x
  [0.92, 1.53] on NSG, 1.03x [1.00, 1.07] / 1.06x [1.01, 1.10] on Vamana; on GIST1M
  one_shot_cap256 is out of range from 0.95.
- `tuned_caps` (DECISIONS 52) was rerun after T1c (DECISIONS 56, caps from 24) on Nov 17:
  made at 11b9c40 (msmarco1m), 72a4432 (msmarco1m_nsg), 10b2bc1 (msmarco1m_vamana) and
  8052b5f (gist1m), committed in 72a4432, 10b2bc1, 8052b5f and 0e92378 (counted, nothing
  timed). one_shot's cap chosen on half A at 0.90, 0.92, 0.95, 0.97, 0.98, 0.99
  (`choice_<target>_one_shot`; "none" is the uncapped candidate, "unreached" means no
  candidate reaches the target on half A): 48, 64, 128, 256, 512, none on msmarco1m; 48,
  64, 128, 384, 768, unreached on msmarco1m_nsg; unreached, 24 (out of range on half B),
  48, 128, 192, 512 on msmarco1m_vamana; 256, 384, 512, 768, none, unreached on gist1m.
  Only Vamana at 0.92 sits at the end of the list (24, both rules). v1
  over one_shot at its chosen cap in distances on half B
  (`v1_vs_one_shot_chosen_*_ndist`) at 0.90 / 0.92 / 0.95: 1.04x [1.02, 1.05] / 1.05x
  [1.02, 1.07] / 1.06x [1.03, 1.10] on msmarco1m, 1.04x [1.02, 1.06] / 1.06x
  [1.03, 1.08] / 1.11x [1.07, 1.17] on NSG; on Vamana a tie at 0.95 (1.02x
  [1.00, 1.04]); on GIST1M 1.05x to 1.08x at 0.90 to 0.97. These are counted; T2 times
  them.
- T2 (`tuned_caps_timed`, DECISIONS 57: one_shot timed at the caps tuned_caps chose) and T2b
  (`--best`, DECISIONS 62: one_shot_best timed beside them) have one run on each experiment, in
  `tuned/caps_timed/` only (timings in `tuned_caps_timed_timings.npz`; quiet run 5's tuned
  records and `tuned_timings.npz` stay as they are): quiet run 7 (Nov 18) on msmarco1m (made at
  2f99a00, committed in 192c66f) and msmarco1m_nsg (made at 192c66f, committed in d3d66d1),
  caps 48, 64 and 128; quiet run 8 (Nov 18) on msmarco1m_vamana (made at 936c34b, committed in
  db72b42), caps 24, 48, 128, 192 and 512, and gist1m (made at db72b42, committed in 0b09256),
  caps 384, 512 and 768. Rows labelled tuned, never the headline. v1 over one_shot at its chosen
  cap in time (`v1_vs_one_shot_chosen_*_seconds`): ties at 0.90 to 0.97 and 0.99 on msmarco1m
  (0.92x to 1.03x) and at 0.90 and 0.92 on NSG, a win at 0.95 on NSG (1.05x [1.01, 1.13]); on
  Vamana ties at 0.95, 0.97 and 0.99 (0.99x, 1.04x, 0.96x) and a win at 0.98 (1.06x
  [1.01, 1.14]); on GIST1M wins at 0.90 to 0.97 (1.02x to 1.06x); a chosen cap not given to
  `--caps` is not timed (msmarco1m 0.98, NSG 0.97 and 0.98). v1 over one_shot_best in time (`v1_vs_one_shot_best_*_seconds`):
  losses at 0.90 and 0.92 on msmarco1m (0.98x [0.96, 0.99], 0.97x [0.95, 0.99]) and at 0.90 on
  NSG (0.97x [0.96, 0.99]); ties at every other timed target (msmarco1m 0.95; NSG 0.92 to 0.97;
  Vamana 0.95, 0.97; GIST1M 0.90, 0.92); Vamana 0.92 has no interval (0.99x) and 0.90 no rule;
  rules on the at32 / at48 grids are not timed (msmarco1m 0.97, GIST1M 0.95, 0.97).
  one_shot_best over one_shot at its chosen cap: 1.03x at 0.90 and 0.92 on msmarco1m and NSG,
  1.03x and 1.06x on GIST1M, 1.03x at 0.97 on Vamana (wins); ties elsewhere.
- The B3 rows of the `baselines` step (DECISIONS 50) have records from quiet run 6
  (Nov 16), made at a00d639 (msmarco1m) and c4642b1 (gist1m), committed in c4642b1 and
  5bcb2c5. Over their own plain HNSW at equal recall (distances; time against the faster
  plain search), at declared targets 0.90 to 0.99: on MS MARCO DARTH+ 0.71x to 1.11x and
  0.50x to 0.96x (mean recall 0.955 to 0.991, whatever the target), and at efSearch 1024
  ("not the authors' setting") DARTH 0.85x to 1.21x and 0.62x to 0.96x, DARTH+ 0.63x to
  1.07x and 0.42x to 0.96x, LAET 0.67x to 1.11x and 0.52x to 0.95x; on GIST1M DARTH+
  1.00x to 1.04x and 0.93x to 0.98x (recall at most 0.963), DARTH+ at 1024 0.97x to
  1.12x and 0.81x to 1.04x (at most 0.983), LAET at 1024 0.97x to 0.98x and 0.83x to
  0.93x at 0.90 to 0.97 (no multiplier reached 0.98 or 0.99 on half A). DARTH at 1024 on
  GIST1M was refused for memory (about 14.7 GiB against a 13 GiB budget).
- Task K (`msmarco1m_k1`, `msmarco1m_k100`, `gist1m_k1`, `gist1m_k100`, DECISIONS 54,
  55) has `offline` and `pareto` records from quiet run 7 (Nov 18), made at d3d66d1
  (msmarco1m_k100), b886a3c (msmarco1m_k1), 856eb78 (gist1m_k100) and b3ca53e (gist1m_k1),
  committed in b886a3c, 856eb78, b3ca53e and 7dbab08; no `timed`, `disk` or `cost`. Budget
  Beam's time speedup at equal recall (`pareto`, fixed ef the fastest plain search) at 0.92 /
  0.95 / 0.97 / 0.98: k = 1 on MS MARCO 1.38x / 1.74x / 1.95x / 2.27x (best other rule 1.06x
  to 1.35x, wins), on GIST1M 1.30x / 1.21x / 1.31x / 1.41x (no interval at 0.98; best other
  rule a tie at 0.95); k = 100 on MS MARCO 0.99x (tie) / 1.03x / 1.12x / 1.23x, a loss at 0.90
  (0.99x [0.98, 0.99]), out of range at 0.99 (best other rule a tie at 0.95, 1.02x to 1.06x
  elsewhere); on GIST1M 1.01x / 1.02x / 1.06x at 0.90 / 0.92 / 0.95, out of range from 0.97,
  and against one_shot a loss at 0.90 (0.99x [0.98, 1.00]) and ties at 0.92 and 0.95. The
  `baselines` step refuses k other than 10. At k = 100 the
  one-shot need model's label is censored for every training query without perfect
  recall@100 within L = 1024: 31.6% on MS MARCO and 68.3% on GIST1M (4.98% and 13.1% at
  k = 10, 0.57% and 1.59% at k = 1), counted on the 20,000 training queries by the
  `censored` step (made at 2420e78, committed in 324eadd, DECISIONS 68), which may weaken
  one_shot there (`docs/EVAL.md`).
- E3 (`msmarco250k`, `msmarco500k`: nested subsets of the msmarco1m bundle with its
  queries) has `offline` and `pareto` records from quiet run 6 (Nov 16), made at 5bcb2c5
  and 95e3733 and committed in 95e3733 and 45d2115; no `timed`, `disk` or `cost`. Budget
  Beam's time speedup at equal recall (fixed ef is the fastest plain search) at 0.95 /
  0.97: 1.22x [1.18, 1.26] / 1.29x [1.23, 1.33] at 250K, 1.27x [1.22, 1.33] / 1.44x
  [1.36, 1.54] at 500K, and 1.33x [1.25, 1.40] / 1.53x [1.44, 1.65] in the committed 1M
  record (quiet run 3, made at 282d174: another run, not paired); over the best other
  rule (one_shot at each) 1.12x / 1.11x, 1.17x / 1.17x and 1.21x / 1.16x.
- The E8 `ablate` step (DECISIONS 53) has records from Nov 16 (half A, nothing timed),
  made at f9adb72 (msmarco1m), 2a6847e (msmarco1m_nsg), 6a234ee (msmarco1m_vamana) and
  5e888ea (gist1m), committed in 2a6847e, 6a234ee, 5fc9350 and f9adb72. On each, v1 and
  one_shot equal the variants records at the 10 rows both read
  (`ablate/checks/variants_match.json`). Results: `docs/ABLATIONS.md`, section "Results" (task W1).
- IMP-A (DECISIONS 58: `bound`, `price` and `depth` in `ablate`, `--ablate-rows`) has
  records from Nov 17 (half A, counted, nothing timed), all made at 5883483 and committed
  in 9ca99e3 (msmarco1m), a2eb210 (msmarco1m_nsg), 44ed6b4 (msmarco1m_vamana) and
  19be78f (gist1m); on each, v1 equals its committed E8 records
  (`ablate/checks/filter_v1_match.json`). vs_v1 at 0.90 to 0.99: the bounds (they see the
  true recall, never a result) bb_exact 1.04x to 2.14x on MS MARCO HNSW, 1.04x to 1.69x on
  NSG, 1.00x to 1.83x on Vamana, 1.16x to 1.91x on GIST1M, bb_done up to 2.52x; the
  per-query prices lose or tie everywhere (price_need_m50 0.86x to 0.99x, price_need_p50
  0.65x to 0.96x). In `depth` the queries the oracle stops at the first checkpoint carry
  most of v1's saving on MS MARCO, where v1 captures about as much of the oracle's saving
  there as one_shot (HNSW at 0.95: 0.68 against 0.69).
- Task G (DECISIONS 60: `gist1m_faissgraph`, the authors' Faiss HNSW graph of GIST1M
  imported read-only, `counted` step, nothing timed) has `offline` and `counted` records
  made at 11a7036 and committed in f4608b3.
  - Our plain search there returns their plain HNSW's top-10 on >= 99.8% of queries,
    with 1.0001x to 1.0003x their distances.
  - Budget Beam over fixed ef in distances: 1.10x to 1.21x at 0.90 to 0.98 (1.10x to
    1.20x on our graph); a tie with the best other rule at 0.98.
  - At each authors' method's recall: 1.06x to 1.20x fewer distances, except a tie with
    DARTH+ at efSearch 1024 at recall 0.977 (1.03x [0.99, 1.07]).
  - Not timed; MS MARCO's authors' index not imported; no reference rows on that
    experiment.
- R1 of Nov 17 (DECISIONS 59: the `rival` family of `ablate`, `rival/rival_choice_*` and
  `rival/boot_spread_*`; not the ladder task R1 of Nov 15) has records (half A, counted,
  nothing timed), all made at a7adcfc and committed in cbf4d41 (msmarco1m), 745829e
  (msmarco1m_nsg), e04ed02 (msmarco1m_vamana) and 5b72f51 (gist1m); on each, v1 equals
  its committed E8 records. The cheapest (row, cap) among 15 one-shot rivals and one_shot
  at every tuned_caps cap beats one_shot at its tuned cap by up to 1.03x on MS MARCO HNSW
  and NSG and 1.035x to 1.058x on GIST1M (ties on Vamana), and no `vs_v1` interval of it lies above 1 (at 0.90 on NSG its point
  is 0.5% below v1's, a tie): v1's
  counted margin over it is 0.995x to 1.07x (point estimates), against 1.03x to 1.30x over
  the default one_shot. Chosen and read on the same half-A queries, so an upper estimate
  of the rival; untimed. Over five bootstrap refits one_shot at its tuned cap over v1
  stays above 1 (smallest 1.005, Vamana at 0.92).
- T1d (`tuned_best`, DECISIONS 61: R1's rival_choice read once on half B, counted,
  nothing timed) has one run on each experiment, made at 22eb8e7 (msmarco1m), b12514f
  (msmarco1m_nsg), 2cebb69 (msmarco1m_vamana) and bd27a5c (gist1m), which differ only in
  committed results, and committed in b12514f, 2cebb69, bd27a5c and 510a0b5
  (`results/<exp>/tuned/best/`, `runs.json` n_runs 1; half-B traces of at32 / at48 in
  `$BUDGET_BEAM_DATA/<exp>/tuned_best/`). v1 over one_shot_best in distances on half B
  (`v1_vs_one_shot_best_*_ndist`): ties at 0.90 and 0.92 on MS MARCO HNSW and NSG (1.005x
  to 1.03x), wins at 0.95 (1.05x [1.01, 1.09] HNSW, 1.09x [1.04, 1.16] NSG) and at 0.97 on
  HNSW (1.10x), ties at 0.98 and 0.99 on all three MS MARCO graphs except a win at 0.98 on
  Vamana (1.07x); on GIST1M 1.02x to 1.04x at 0.90 to 0.97 (a tie at 0.90), no interval at
  0.98. one_shot_best over one_shot at its tuned_caps cap: 1.03x to 1.05x at 0.90 and 0.92
  on HNSW, NSG and GIST1M (above 1), ties above. A second run needs `--again`.
- IMP-B (DECISIONS 63: the `signal` and `final` families of `ablate`, half A, counted,
  nothing timed) has records made at da62780 (msmarco1m), a25ce21 (msmarco1m_nsg), 324593b
  (msmarco1m_vamana) and 8be548b (gist1m), which differ only in committed results, and
  committed in a25ce21, 324593b, 8be548b and 07cb119. On each the zero-column signal row
  equals the committed no_change records (`ablate/checks/signal_zero_match.json`).
  Verdicts (`scripts/ablate_table.py --verdicts`, at 0.95 and 0.97):
  - every Budget Beam signal row (mem_first, need_feat, mem_need, profile, cohesion and
    their `_h1`) is DROP: `vs_no_change` 0.977x to 1.035x and `vs_v1` 0.979x to 1.036x,
    every interval holding 1 except mem_first on msmarco1m at 0.95 (0.98x [0.96, 0.9999]
    against no_change);
  - the four one-shot twins and p_final_w1 / p_final_w8 are EFFECT (-): the twins'
    `vs_no_change` is 0.77x to 0.93x (they need 1.08x to 1.30x its distances), and the
    better twin over profile or cohesion is within 0.03 of the better of one_shot and
    one_shot_cap256 over v1 at every target (point estimates, `--verdicts` twin table);
    p_final's `vs_v1` is 0.79x to 0.89x on the MS MARCO graphs and 0.975x to 0.989x on
    GIST1M;
  - information only: the signal rows' half-A distances are 0.92 to 1.01 of R1's
    rival_choice (unpaired, chosen on the same queries).
  No row is a candidate for a timed row. cohesion's linear scan would cost about 2,200
  id comparisons per checkpoint on MS MARCO HNSW and NSG, 2,400 on GIST1M and 5,500 on
  Vamana (`id_comparisons_per_checkpoint_half_a`).
- IMP-C2 (DECISIONS 64: `frontier_plus`, `frontier_plus_h1` and their one-shot twins in
  family `signal`, the seven values of `bb/frontier_ext.h` from a separate trace, half A,
  counted, nothing timed) has records made at 591de8d (msmarco1m), 9b47549 (msmarco1m_nsg),
  2653256 (msmarco1m_vamana) and f4e8f88 (gist1m), which differ only in committed results,
  and committed in 9b47549, 2653256, f4e8f88 and cd95a00; on each the ext traces equal the
  default traces bit for bit, v1 equals its committed records and the zero-column row equals
  no_change. Verdicts (`--verdicts`, IMP-B's thresholds, at 0.95 and 0.97):
  - frontier_plus is DROP: `vs_no_change` 0.96x to 1.02x, `vs_v1` 0.96x to 1.02x; at 0.95 it
    needs more distances than no_change on msmarco1m (0.979x [0.959, 0.996]) and than v1 on
    NSG (0.963x [0.949, 0.995]); every other interval holds 1;
  - frontier_plus_h1 is DROP: 0.98x to 1.03x against both, every interval holding 1 except
    on Vamana at 0.97 (1.030x [1.001, 1.055] against no_change, 1.031x [1.002, 1.054]
    against v1; one experiment and an estimate of 1.0296, below 1.03, so not PASS-A);
  - the twins are EFFECT (-): `vs_no_change` 0.78x to 0.94x; the better twin over
    frontier_plus is within 0.05 of the better of one_shot and one_shot_cap256 over v1 at
    0.90 to 0.97 (point estimates, twin table);
  - information only: frontier_plus's half-A distances are 0.93 to 1.00 of R1's
    rival_choice (unpaired, chosen on the same queries; Vamana 0.90 out of range).
  No row is a candidate for a timed row. Mean counts per half-A checkpoint at the 50% band:
  about 1,400 entries on MS MARCO HNSW and NSG, 2,200 on Vamana, 2,700 on GIST1M
  (`ext_count_means_half_a`).

- Task K1-a (DECISIONS 69: `msmarco1m_vamana_ssd`, every expansion's node record read from
  the SSD, uncached, on the timed search path) is configured and tested on synthetic data
  (the SSD search equals the in-RAM one for every policy on Vamana and NSG); its node file
  was written on Nov 21 (4,096,000,000 bytes, 6.1 s wall). `pareto`, `tuned_caps_timed`
  (caps 48, 128) and `disk_check` records from the quiet run of Nov 22, made at d97b756 and
  committed in eed55e1; no `timed`. Budget Beam over fixed ef in time 1.28x / 1.70x / 1.93x
  / 1.61x at 0.95 / 0.97 / 0.98 / 0.99 (1.02x at 0.92, no interval; out of range at 0.90);
  over the best other rule 1.03x [1.003, 1.17] at 0.95, 1.10x at 0.97, 1.17x at 0.98, a tie
  at 0.99; over one-shot at its tuned cap a tie at 0.95, 1.06x [1.01, 1.13] at 0.97.
  Measured over modelled time 1.11 to 1.14 (`disk_check`, rounded); an implied read 0.073 to
  0.075 ms against 0.065 ms on Nov 15; measured speedups 0.001 to 0.037 below the modelled
  ones (Budget Beam within 0.032), one 0.007 above. Milliseconds differ between the two runs
  (fixed ef 2.88 ms at 0.95 in pareto, 3.43 ms in tuned_caps_timed): only ratios within one
  run compare. The walk is steered by distances from vectors in RAM, not compressed codes:
  not a DiskANN reproduction; one SSD, queue depth 1, no read overlap.
- Task K1-b: the app shows msmarco1m_vamana_ssd as a fifth graph ("MS MARCO 1M · Vamana ·
  SSD, real reads": Results, Live, and a separate Overview row). Its counted export, groups
  and replays are checked equal to msmarco1m_vamana's; its probes and live timings run on
  the SSD session, which has no clock at each checkpoint, so its probes give whole-query
  times only (`stage_us` null, no path probe). Sections with no SSD records (authors' code,
  tuned_pareto, one_shot_best, k, holdout, loaded) say "not run for this graph".
- Task R1 of Nov 22 (DECISIONS 70): the two real-load runs of Nov 21 (made at c220cf1) are
  copied into `results/msmarco1m/realload/` and `results/gist1m/realload/` (run.json; the
  per-request npz files are not copied) with a table.txt: engine only, one laptop.
- Task EB1 (DECISIONS 71): `msmarco1m_bgebase` (bge-base, 768-d) and `msmarco1m_bgelarge`
  (bge-large, 1024-d) and their six configs, tested on synthetic data (stand-in model).
  bge-base is built: `offline` records on HNSW, NSG and Vamana (committed in 76cb72f);
  `pareto` on NSG and Vamana and `tuned_caps` and `diagnose` on all three from its quiet run
  1 (Nov 25, committed in 239c81a to 76301ae); no timed record on HNSW. EB1b (DECISIONS 72):
  `msmarco1m_bgebase.yaml` keeps only the Faiss HNSW reference, as bgelarge and gist1m (both
  references at 768-d put the 16 GB Mac into 6.3 GB of swap, Nov 24), decided before any
  timed bge-base record; the NSG and Vamana configs are unchanged. bge-large is not built: no
  bundle, graph, trace, model or record exists. Runs on them will not be paired with
  bge-small's; how they are read: `claude/budget-beam-bgebase-reading-rule.md` (project doc).
- Task EB2 (DECISIONS 73): R1, `tuned_best` and `tuned_caps_timed --best` are runnable on the
  three bge-base experiments after `ablate --ablate-rows v1` (tested on synthetic data); no
  ablate, rival or tuned/best record of bge-base exists yet.
- Task UI-EB (Nov 25): the three bge-base experiments are Results-only in the app
  (`demo/embedding.py`; never live, Overview or Load Test). Their export, groups and replays
  are not generated yet (commands: `demo/README.md`, "bge-base on the Results page"). The
  fixtures `demo/fixtures/export_msmarco1m_bgebase*_0.95.json` are records-only previews
  until then.

## Evaluation
Every task follows docs/EVAL.md (true, not inflated results).
- IMP-O (`overhead`, DECISIONS 65) was re-run quietly in quiet run 8 (Nov 18) on msmarco1m
  (made at 29826e2, committed in 480a0a5; replaces the provisional run of 6f89922) and gist1m
  (made at 480a0a5, committed in 936c34b). On the same work v1 costs, per distance, 1.06x plain
  search's time on MS MARCO at 0.95 and 0.97 (resume +3.0% / +3.5%, features +0.9% / +0.7%,
  model +2.2% / +1.8%; taking from the pile and restarting stages -0.3 / +0.1 us per query)
  and 1.03x on GIST1M (resume +2.4% / +2.4%, features +0.3% / +0.3%, model +0.5% / +0.3%;
  pile and restart +9.3 / +14.6 us per query, +0.7%) (`results/<exp>/overhead/`,
  `docs/DESIGN.md`).
