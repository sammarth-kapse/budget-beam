# Budget Beam UI handoff

## December 8, 2026 · UI-4d (Claude Code)

- Results opens on MS MARCO NSG at 0.95 (was 0.97) on every load and reload (`PAGE_DEFAULTS.results`); Live still opens on HNSW 0.97 with the #2754 / #4919 pins; e2e checks both. Checks (Dec 8): production build; `make test` 617 passed, 1 skipped; `make test-app` 188 passed, 5 skipped; e2e 61 passed. app/README.md's defaults and pin lines brought up to date (they still said Results 0.97, Live 0.95 and the pre-UI-4c rule).

## December 8, 2026 · UI-4c: Live opens at 0.97, pinned first samples, smaller L label (Claude Code)

- Live opens on MS MARCO HNSW at 0.97 on every load and reload (`PAGE_DEFAULTS.live`); Results stays NSG 0.97.
- At HNSW 0.97, #2754 ("how big is a nether portal?") is a Hard member in the groups file but not one of the 25 curated Hard samples (which start with #2193, #42, #1441). As decided, Hard now pins it from the group: `LIVE_FIRST_SAMPLE`'s query goes first and is selected wherever the groups file counts it as a member of that group at the graph and target, ahead of the curated list (kept whole and in order, no duplicate: 26 entries for Hard at 0.97). Where it is not a member (HNSW 0.90, 0.98, 0.99; NSG except 0.95; Vamana except 0.92) the curated list shows unchanged and nothing is selected. #4919 follows the same rule in Easy (a member at every target on HNSW and NSG, none on Vamana; at 0.97 it is curated sample 17 and moves up). No pin while the list loads or when it is empty. Group membership, the exports and the curated samples are unchanged.
- Search walk: the L label is 40% of its UI-4 size (21 px on the 640 × 300 canvas, about 20 px digits at 1920 × 1080 against 11 px caption digits, 1.8×). It is placed by its glyph box, so the right and bottom insets are equal (17 px at 1920, 13 px at 1440). It stays behind nodes and edges in the same faint grey, the same size in both panels, and covers no node at #2754 (checked against the walk's projected points). The canvas carries the label's box in `data-l-box` for the tests.
- Tests: the Live default (load, reload, apart from Results) is now HNSW 0.97; Hard and Easy pin and select #2754 and #4919 at 0.97 (26 Hard entries); no pin at HNSW 0.98 or NSG 0.97 for Hard, or for Easy when the groups file is served without #4919; the L label in both panels is at most 2.5× the caption's digit height, with equal insets and no node under it, and changes with the step. Live tests written for 0.95 now select it (`gotoLive`).
- Checks (Dec 8, Playwright with installed Chrome): production build; `make test` 617 passed, 1 skipped; `make test-app` 188 passed, 5 skipped; `npm --prefix app/web run e2e` 61 passed. Live and the search walk viewed at 1920 × 1080 and 1440 × 900 (Hard selects #2754 from 26 entries, Easy #4919; walk at steps 0 and 80). Screenshots: `$BUDGET_BEAM_DATA/app/shots/ui4c/`.

## December 8, 2026 · UI-4b: Overview description and full-width headline table (Claude Code)

- The Overview description's last two lines now read "The search continues while that gain per unit of work beats a threshold." and "One threshold for every query: search stops wherever more work adds too little recall."
- The headline table spans the card. The page measures each column's content (header and cells) and sets one gap (`--gap`, at least 20 px) between every pair of neighbouring columns, 24 px at the card's edges; table layout alone would share the slack in proportion to column widths. Below 20 px gaps the table scrolls sideways (about 1,000 px wide windows). Alignment is unchanged: Graph and Best other rule left, numbers and intervals right in tabular figures; the graph name still spans its two rows. The empty filler column is gone, and the last group's divider now runs under every column (the last row keeps its bottom border).
- Docs: AGENTS.md's screen-words rule no longer requires the "quiet-machine records" label: recorded numbers on Overview and Results come only from committed records; live numbers appear only on Live and the search walk, never beside recorded results, labelled "live, this laptop". `docs/UI_CONTEXT.md` now describes UI-4 (no SSD card on Overview, per-page defaults and first samples, the walk at step 0, "threshold", the four description lines, the full-width table, the group lines).
- Tests: the Overview copy check has the new lines; a new e2e test checks at 1920 × 1080, 1440 × 900, 1280 × 720 and 1000 × 720 that the table is at least 98% of the card's inner width (or scrolls, below 1280 only), gaps are equal within 4 px, every header's edge is within 2 px of its cells', number cells use tabular figures, and the last divider is as wide as the table.
- Checks (Dec 8, Playwright with installed Chrome): production build; `make test` 617 passed, 1 skipped; `make test-app` 188 passed, 5 skipped; `npm --prefix app/web run e2e` 60 passed. Overview viewed at 1920 × 1080 and 1440 × 900 (and 1280 × 720 with the drawer open, 1000 × 720): gaps 119 px, 66 px, 25 px and 20 px (scrolling), no overlaps. Screenshots: `$BUDGET_BEAM_DATA/app/shots/ui4b/overview_ui4b_*.png` (the e2e run's other screenshots are in the same folder).

## December 8, 2026 · UI-4: wording, defaults and layout (Claude Code)

Wording, defaults and layout only: no number, record, export or chart value changed. Screen text says "threshold" for Budget Beam's stopping rule wherever it said "price" (code identifiers and data fields keep `price`).

- Overview: the description is four lines (checkpoints, the GBDT's predicted gain, one shared threshold, one threshold per target). The headline drops its source line and the two lines under it; one caption remains ("Speedup over the fastest other untuned rule at equal recall (1.21× = 21% faster)."). Columns are sized to their content with one padding everywhere (10 px a side, 16 px from 1536 px) and the slack in an empty last column; the graph name spans its two rows on two lines (a row under it starts with its Target cell, which keeps the column padding, not the first-column inset). The chart title drops "· quiet-machine records". The SSD card is gone from Overview only (Results, Live and the server's `/api/overview` keep it); the chart card follows the headline with no gap.
- Results: opens on MS MARCO NSG at 0.97 on every load and reload (`PAGE_DEFAULTS.results`); Live opens on MS MARCO HNSW at 0.95 (`PAGE_DEFAULTS.live`). The store keeps one graph and target per page for the visit; nothing is stored across reloads. "quiet-machine records" is gone from the page (Live's tuning notes keep it for the recorded rows they quote). The methods chart lost its point note and its gap notes; the lane labels keep the full reason in their tooltip. Query groups: one line per group ("Label: definition", at most 16 words), the bge-base reference note, the "separate run" and "own baseline" notes and the counted-replays paragraph are gone; under the comparison, outcome groups (Hard, Later stop, More work or lower recall, Typical savings) get one line: "Groups are chosen by outcome; ratios describe these queries, not a kind of query." All and Easy get none.
- Live: the footer sentence ("Live on this laptop: warm caches, ...") is gone; neither CLAUDE.md nor app/README.md required it, and the "live, this laptop" labels stay. Hard lists "how big is a nether portal?" (#2754) first and selects it when Hard is chosen; Easy does the same with "define pragmatic idealism" (#4919) (`LIVE_FIRST_SAMPLE`). Only a query already in that list moves; nothing is added, and other entries keep their order.
- Search walk: opens at step 0 (the entry point, no visited nodes, "Not started", "No results yet."), and so does each new method pair. The current L (the list size of the first checkpoint at or after the step) is drawn large and faint in the bottom-right corner, under the edges and nodes, and named in the canvas's label. Step 0 shows the record's distances before the first expansion (for example 97 on HNSW, the upper-layer descent), not 0: the step and hit counters start at 0, the distance count is the recorded one. The ranked and exact tables' number columns (Rank, Base row ID, Squared L2) are right-aligned in tabular figures under right-aligned headers; Passage's header starts where the passage text does.
- Tests: new e2e checks for the Overview copy and column gaps (equal within 1 px, at least 19 px), the SSD card's absence and no gap, Results' default on load and reload with the group lines and no quiet-machine wording, Live's default on load and reload apart from Results, the Hard and Easy first samples, walk step 0 with its L label (attribute, label and canvas pixels) and L following the step, and header/cell text edges within 2 px in both result tables. Tests written for MS MARCO HNSW at 0.95 on Results now select it (`gotoResults`). The no-overlap checks are unchanged; the SSD card's overlap check now covers the headline.
- Screenshots (1920 × 1080, with 1440 × 900 in a subfolder): `$BUDGET_BEAM_DATA/app/shots/ui4/`.
- Checks (Dec 8, Playwright with installed Chrome): `make build`; production build; `make test` 617 passed, 1 skipped; `make test-app` 188 passed, 5 skipped; `npm --prefix app/web run e2e` 59 passed. Overview, Results (All and Hard), Live, the ranked table and the walk at steps 0 and 60 viewed at 1920 × 1080 and 1440 × 900: no overlapping labels; no "price" in any screen text, tooltip or label.

## December 1, 2026 · UI-3e

- On MS MARCO NSG with bge-small in Time mode, the gap lane centered the full 0.99 one-shot best reason on its tick. It extended into the 0.98 “not timed” label.
- The lane now maps record status prefixes to “not timed”, “no rule”, “out of range” and “no record”. Other statuses display “unavailable”. The full reasons still appear below the chart.
- The chart measures label boxes after layout and again when the lane width or fonts change. Labels with less than 4 px between them merge if their combined text fits. Otherwise the lane adds a row. Overview uses the same layout for its gap and missing-interval annotations beneath the plot. The fixed-ef 1× label sits in the methods plot’s right margin. Axes skip crowded tick labels, and comparison row text and the axis caption can wrap.
- Playwright’s `expectNoTextOverlap` reports both texts when their visible boxes overlap by more than 1 px in each dimension. It checks both Results cards at 1280 × 720 and 1920 × 1080 across all graph, available embedding, measure and target combinations, with all methods enabled. It also checks the Overview chart and SSD card and the Live path card. The NSG regression covers separate labels, a merged label and the extra-row fallback.
- Verified on December 8 (Claude Code, Playwright with installed Chrome, outside any sandbox). Fixes:
  - The tick fitter hid the 0.95 x tick on Overview (1920 × 1080): the axis title's text box sat 1 px into the tick row. Ticks are now crowded only when within 4 px side by side and overlapping by over 1 px vertically (`usePlot.ts`), and both target charts give the x-axis title 6 px more room (`marginBottom` 46, `labelOffset` 40).
  - The e2e clearance check of the fixed-ef 1× label measured the chart React was replacing (0 px after the embedding switch; at 1920 it read the 1280 layout). It now waits for the SVG drawn at the viewport's width and polls the clearance (still ≥ 4 px).
  - `test_checkpoint_times_come_from_the_instrumented_pass` asserted a monotone path, which UI-3c dropped (each checkpoint is its own block, kept as measured, a dip named in `path_note`). It is timing-dependent on the tiny synthetic graph, not shared state. The test now checks the contract: no dip and no note, or exactly the dips named.
  - `test_demo_realload` failed once (load 2.5 not flagged overloaded): the test measured capacity with 3,000 requests (about 24 ms), so a slowdown elsewhere could cut every open-loop rate. Alone, 20 measurements vary by 5% at 3,000 and 1% at 30,000. The test now uses the production `CAPACITY_N` (30,000); the assertion is unchanged.
- Checks: production build; `make test-app` twice (run 1: 187 passed, 5 skipped, the realload failure above; run 2: 188 passed, 5 skipped), then both changed test files (19 passed); `npm --prefix app/web run e2e`: 56 passed. Overview, Results and the Live path card viewed at 1920 × 1080 and 1440 × 900: no overlapping labels.

```sh
BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 \
  APP_SHOTS_DIR="$HOME/bb-data/app/shots/r3e" npm --prefix app/web run e2e
```

## December 1, 2026 · UI-3d

- Overview plots the three in-RAM MS MARCO graphs from `/api/overview`. The 0.90 gap names Vamana. The trend sentence and separate SSD card keep their existing wording.
- Results has the comparison and "Methods across recall targets", with one divider. The methods chart uses its existing thin vertical line for the selected target. The Results info popover describes the remaining chart.
- Removed the standalone saving card, its trend sentence and unused helpers. `TargetCurve.tsx` still draws the Overview chart.
- Updated Playwright coverage for the three Overview series, the two Results cards and the selected-target line’s position before and after a target change.
- The production build passed. `make test-app` passed with 188 passed and 5 skipped. Playwright discovered 54 tests. Browser verification remains pending in regular macOS Terminal because the Codex sandbox blocks native browser launches.

```sh
BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 \
  APP_SHOTS_DIR="$HOME/bb-data/app/shots/r3d" npm --prefix app/web run e2e
```

## November 30, 2026 · UI-3c: run order of the live timings (Claude Code)

- **Probe (`demo/probe.py`).** Each rule's runs are back to back after one discarded warm-up. The rules' block order rotates per call. The path comes after the rules, one block per checkpoint: for checkpoint i, the plain search over grid[:i+1], 30 runs after one warm-up. stage_us[i] is that block's median total. Values are kept as measured; if they are not non-decreasing, `probe.path_note` reads "checkpoint times measured separately; not monotone at L …", and Live shows it under the path card (`path-note`). Every ProbeMismatch check runs on every repetition, warm-ups included. The path's work is checked against the cached trace at each checkpoint.
- **Timed loop (`demo/live.py` `time_methods`).** Same blocks: each method's 100 runs back to back after one warm-up, the order rotated per query; same medians and p10 / p90; TIMING_NOTE updated. The export and replay notes describe the new order for any future export.
- **Why.** In both the interleaved probe and the timed loop, a run right after a larger search (L 512 / 1024) ran on flushed caches. With the path last as one full-grid run, the path itself became the slow one (its clock at L 192 rose to ~290 µs against Budget Beam's 195 µs).
- **Check (#2193 at 0.95, HNSW, 5 live calls, worker thread, nothing else running; warm cache; nothing written):**

| call | method | L | probe µs | timed µs | path at stop µs | probe / timed | probe / path | guard |
|---|---|---|---|---|---|---|---|---|
| 1 | Budget Beam | 192 | 197.4 | 196.3 | 188.7 | 1.006 | 1.046 | drawn |
| 1 | fixed ef | 100 | 108.3 | 108.0 | 101.3–126.3 | 1.003 | 1.069 / 0.858 | drawn |
| 2 | Budget Beam | 192 | 196.1 | 191.3 | 186.7 | 1.025 | 1.050 | drawn |
| 2 | fixed ef | 100 | 108.6 | 108.4 | 101.2–126.0 | 1.002 | 1.074 / 0.862 | drawn |
| 3 | Budget Beam | 192 | 197.2 | 192.2 | 187.2 | 1.026 | 1.053 | drawn |
| 3 | fixed ef | 100 | 108.0 | 108.8 | 101.3–126.1 | 0.993 | 1.067 / 0.857 | drawn |
| 4 | Budget Beam | 192 | 196.6 | 191.6 | 186.8 | 1.026 | 1.052 | drawn |
| 4 | fixed ef | 100 | 108.5 | 108.9 | 100.9–126.0 | 0.996 | 1.075 / 0.861 | drawn |
| 5 | Budget Beam | 192 | 196.4 | 191.7 | 186.7 | 1.025 | 1.052 | drawn |
| 5 | fixed ef | 100 | 108.3 | 108.1 | 101.1–126.4 | 1.002 | 1.072 / 0.857 | drawn |

  fixed ef stops at L 100, between checkpoints 96 and 128: both clocks are given. The guard (`LiveSearch.tsx`, unchanged) passes on every call.
- **Stored times.** Probe times stored before UI-3c have a run-order bias (a rule after the L 1024 path ran ~1.5x slow); not shown in the app; regenerate before any use. The same holds for the live timed medians in stored live fixtures (`demo/fixtures/live_*.json`). Nothing was regenerated.
- **Guard (`app/web/src/lib/guard.ts`, moved out of `LiveSearch.tsx`).** Lower bound now `GUARD_BELOW` = 0.95 x the path's clock at the checkpoint at or below the stop (was 1.0); upper bound unchanged, `GUARD_ABOVE` = 1.25 x the checkpoint at or above. Why: the path is a staged search and carries resume overhead, so a plain search stopping between checkpoints can finish a little under it. On #711 at 0.95, fixed ef (L 100) measured 0.997 to 1.004 of the path's clock at L 96 over 3 calls and tripped the old bound on one. 5% = the probe-to-timed noise measured in UI-3c. The boundary test ("guard: …" in `app.spec.ts`): 0.949 trips, 0.95 and 0.997 draw, 1.25 draws, 1.251 trips. The mocked guard test's "below" total moved from 140 to 137 µs (0.942 x 145.48).
- **e2e.** The three Live tests that UI-3b relaxed are strict again: on #711 and on #2193 at 0.95 (Time mode), Budget Beam's marker (and fixed ef's) is drawn and there is no `path-disagree` line. The third ("missing match…") serves the stored fixture `live_msmarco1m_vamana_0.9_2193.json`, made before UI-3c's run order, whose probe trips the guard (Budget Beam 101.6 µs against a path clock of 48.5 µs at L 16). It asserts the refusal in Time mode and the drawn marker in Distance mode.
- **Tests.** `demo/tests/test_demo_probe_order.py` (10): block order, warm-ups discarded, per-checkpoint path blocks, a non-monotone path kept and named, rotation per call, a wrong stop raising on a warm-up and on a kept run, a path checkpoint off the trace raising, SSD totals, and the timed loop's order and checks. `test_demo_export` accepts a non-monotone path only with its note.
- **Remaining.** Regenerate the exports, replays and live fixtures before any probe time from them is used.

## November 30, 2026 · UI-3b: review fixes (Claude Code)

**Live.**
- The saved run is gone from the path chart: its dashed series, hollow markers, legend line and the "saved …" figures in the band note and method stops. The chart shows the live run only, as before UI-3. `lib/replay.ts` (used only by it) is deleted; the server's `/data/replays/` endpoint stays.
- Every time in words is the timed pass's median, the table's number. The band note reads "73% more time (timed, 100 runs, this laptop)" and each method stop reads "212.7 µs (timed, 100 runs)". The instrumented probe only places the path and the markers on the x axis.
- Guard: a method's marker is drawn only if its probe total is between the path's own clock at that method's stop and 1.25 times that clock. A stop between two checkpoints uses the clocks of the checkpoints on either side. Otherwise the marker and the band are left out, and one line says "This query's path and totals were timed separately and disagree; this laptop is not a quiet machine." No number is adjusted.

**3c, why the probe disagreed (#2193 at 0.95, HNSW).** The live probe and the timed pass were run ten times each per phase in one process, with no other engine running, on a worker thread as the server does. This used a scratchpad script; it wrote no records and changed no timed code. Per-run medians in µs:

| run | BB probe | BB timed | fixed probe | fixed timed | path at BB's stop (L 192) |
| --- | --- | --- | --- | --- | --- |
| 1 (first after load) | 314.8 | 208.4 | 123.8 | 122.9 | 202.2 |
| 2 | 301.9 | 206.5 | 125.5 | 122.5 | 199.6 |
| 3 | 309.4 | 208.6 | 125.2 | 122.8 | 202.7 |
| 4 | 304.1 | 206.4 | 123.2 | 122.2 | 196.8 |
| 5 | 301.1 | 206.3 | 123.1 | 121.3 | 198.3 |
| 6 | 303.8 | 205.6 | 122.3 | 121.5 | 201.5 |
| 7 | 305.8 | 205.5 | 123.1 | 121.5 | 202.4 |
| 8 | 306.2 | 206.6 | 123.2 | 122.3 | 199.9 |
| 9 | 311.6 | 207.1 | 123.8 | 122.8 | 200.5 |
| 10 | 303.3 | 206.2 | 123.0 | 121.7 | 197.5 |

Medians of the ten runs in each other phase:
- QoS user-interactive: 304.9 / 205.8 / 123.1 / 121.8.
- QoS background (forced onto the efficiency cores): 2,997 / 1,866 / 864 / 901.
- During an NSG load: 331.0 / 212.7 / 128.3 / 125.2.
- After the NSG load: 305.6 / 203.9 / 120.0 / 118.4.

The gap is systematic, not noise: Budget Beam's probe is 1.53 times the path at its stop in every quiet run. It is not the first run after a load, not the efficiency cores (default and user-interactive QoS give identical numbers), and not the NSG load (which adds 0–30% to everything).

The cause is the probe's run order. `demo/probe.py` interleaves the full-grid path (the plain search to L = 1024) with the rules in rotated order. Budget Beam is the first rule key, so it always runs right after the path, except in the one round in twelve where it opens the round. Its raw repetitions show exactly that: about 300 µs, with about 210 µs once every twelve.

A controlled check confirmed it. Each pass was timed right after a chosen predecessor, 40 repetitions each, medians:

| predecessor | BB timed | BB probe | fixed timed |
| --- | --- | --- | --- |
| itself | 193 | 197 | 124 |
| fixed ef | 186 | 189 | 107 |
| full-grid path, L 1024 | 299 | 304 | 181 |
| plain fixed ef, L 1024 | 304 | 306 | 177 |
| plain fixed ef, L 512 | 271 | 274 | 164 |

The timed pass slows the same way. A large search evicts the vectors the next search reads, so it runs from colder caches. The instrumented loop is not slower in itself: on the same plan, without the path before it, it takes 202 µs.

So the probe's totals compare Budget Beam cold against fixed ef warm, while the timed pass (no path in its rotation) compares both warm. Thread QoS would not fix this, and no change is proposed for it. A fix would belong in `demo/probe.py`, for example running the path in its own rounds after the rules, or discarding the run after it. That is timed-adjacent code and was left unchanged.

**Results.**
- Groups other than All give no win / loss / tie verdict. The ratio column is headed "Time ratio" or "Distance ratio". The last column gives the pre-UI-3 wording (`costAndRecall`, e.g. "slower · higher recall"). The status list no longer falls back to a verdict as a reason. HNSW 0.95 Hard: Budget Beam reads 0.56× · slower · higher recall (0.785 / 0.626). All keeps the records' verdicts. The tuned rows' tooltip still quotes the all-queries same-night pair (equal recall, scoped "All 2,500 test queries").
- Budget Beam is the first row in every comparison; the other rows stay sorted by value.
- Dot-and-interval tracks: the shared domain covers every value and interval end (the 0.3 floor is gone; ticks go down to 0.05), and each strip clips to its track. Recall target's 0.18× on Hard is inside its track.
- "How the saving changes with the recall target" shows one series, the measure Time / Distances selects. The title, legend and axis name the measure, and there is one trend sentence. HNSW bge-small, time: "Budget Beam's saving in time rises from 1.13× at 0.90 to a peak of 1.63× at 0.98, then falls to 1.53× at 0.99." Distances: "… from 1.17× at 0.90 to a peak of 1.70× at 0.98, then falls to 1.58× at 0.99." Both were checked against `results/msmarco1m/pareto/*_budget_beam.json`.
- New last card, "Methods across recall targets" (`charts/MethodCurves.tsx`):
  - Each method's own recorded row at every target (`doc.targets[t].recorded.rows`): time speedup over the fastest plain search, or counted distances against fixed ef. Never absolute ms.
  - The fixed-ef 1× line is labelled.
  - Method picker chips: Budget Beam always; one-shot best tuned variant and fixed ef by default; nothing stored.
  - Methods keep their colours and markers; tuned rows are hollow and dashed with a "tuned" badge. A missing interval is a hollow marker with no bar.
  - Gaps sit in a lane per method aligned to the targets, with each gap's full status listed below the lane.
  - On MS MARCO HNSW, one-shot best has rows at 0.90 to 0.95 and is "not timed (grid at32)" at 0.97. At 0.98 and 0.99 the record says "not timed (T2b times 0.90 to 0.97 only)": it has a counted rule there (`tuned/best/choice_0.98_one_shot_best.json`, `choice_0.99_…`) but no timed one. That is shown as recorded, rather than "no rule".
- The SSD disk check now sits under the comparison, so the methods card is last.

**Overview.** The "out of range" label starts at 0.90 just below the 1× line. The y axis gains room for two lines there.

**Checks.**
- Full Chrome e2e: 54 passed, 0 failed (1.8 min). Command: `BUDGET_BEAM_DATA=$HOME/bb-data PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR=$HOME/bb-data/app/shots/ui-3b`. Use a port no other server holds: the suite reuses a server already on its ports.
- The first full run had 10 failures, all fixed:
  - tests still expecting the old behaviour: the saving chart ignoring the switch; the Live note wording;
  - a separator locator that now matches two dividers;
  - text that Plot wraps into lines;
  - the gap lane overflowing for a moment after a resize (now clipped);
  - live tests expecting Budget Beam's marker. On real live runs the guard now hides it (see 3c), so they check "drawn, or named in the disagreement line" (`expectMarkers`).
- `make test-app`: 178 passed, 5 skipped. Production build and `tsc` pass.
- Every changed screen was checked at 1280 × 720, 1440 × 900 and 1920 × 1080 (Results All and Hard in both modes, the saving chart, the methods card, Overview's curves, Live's path card).

**Remaining.**
- With the guard, Budget Beam's marker is hidden on most live queries, because the probe always runs it right after the full-grid path (3c). The proposed fix is in `demo/probe.py` and needs the user's go-ahead.

**Docs.** `app/README.md` and `docs/UI_CONTEXT.md` describe the state after this task:
- no replay on Results or Live;
- two resident engines plus one slot;
- the beam logo and `LOGO_NAME`;
- the three Results charts;
- how Live times are quoted and guarded.

## November 30, 2026 · UI-3: one comparison, saving by target, resident engines, beam logo (Claude Code)

Claude Code edited `app/web` for this task (user decision, Nov 30; dated line in `AGENTS.md`). Step 0 committed Codex's UI-EB frontend as found (`b372d11`), after `4f54280` fixed the stale bge-base fixture test. Two K1-c e2e tests failed at HEAD before Step 0 (they looked for the SSD note inside the group card and the search walk); both are rewritten here, not deleted.

**Top bar (Results, Live, Overview).** Every control is 36 px high with the same border, radius and 15 px text. The graph select has a fixed 21 rem width, so the bar never shifts when the graph changes. At 1280 px the bar wraps only between whole controls. The embedding control is always in place: the trigger reads "Embedding · bge-small" or "Embedding · bge-base" (`valueText` on `components/ui/select.tsx`), and the list reads "bge-small (384-d)" and "bge-base (768-d)". On GIST1M and SSD it is disabled, reads bge-small and has the tooltip "bge-base was run on MS MARCO HNSW, NSG and Vamana only." The graph lists keep EXPERIMENTS order (HNSW, NSG, Vamana, GIST1M, SSD).

**2d, label vs record.** The label never disagreed with the record drawn: a 61-step random sequence of graph, embedding, key and Live round trips found 0 mismatches. The Nov 30 screenshot is explained by Radix typeahead. After a graph is chosen with the mouse, focus stays on the select; pressing M (Time / Distances) then moved the graph to the next item starting with "M" (HNSW to NSG) and did not toggle the mode, so NSG's 1.41× [1.36–1.50] appeared while the user expected HNSW. Fixed: closed select triggers ignore typeahead, and page shortcuts (M, G, 1 to 6) work while a closed select has focus (`lib/store.tsx` `useKeys`). The graph trigger's text is now derived from the store's experiment (`labelOf(exp)`), and the comparison card prints the graph and embedding drawn (`comparison-graph`).

**Results.**
- The per-query replay is gone from Results (QueryReplay, MemberPath, SavedExamples, the member picker, the two-column grid and their CSS). `lib/replay.ts` and `/data/replays/…` stay for Live.
- One method comparison, full width: group All shows the published rows (`targets[t].recorded`) with the subtitle "at exactly <t> mean recall · all 2,500 test queries · quiet-machine records". Any other group shows its `at_target` rows in the same layout, titled "<group> · <n> test queries", with a mean-recall column (method / reference) and the out-of-range / not-timed status list below. The authors' block, SSD pairs, oracle note, disk check and info popover stay. Under other groups, a line says these whole-benchmark records are under All queries.
- One name per row: "One-shot, cap per target (128 here)" and "One-shot, best tuned variant (cap 192)", the cap taken from the record (`methodName` in `lib/data.ts`; used in the comparison, MethodTable and Live's method stops).
- Below a divider, "How the saving changes with the recall target" (`charts/TargetCurve.tsx`, `lib/curves.ts`). It plots the export's recorded Budget Beam row at every target (time vs the fastest plain search; counted distances vs fixed ef), with interval error bars, hollow "no interval" points and "out of range" gaps. A thin line marks the selected target; the target buttons and the Time / Distances switch change nothing else. The sentence for MS MARCO HNSW bge-small is the expected one, word for word.

**Overview.** No graph select and no row highlight. New card "MS MARCO 1M (bge-small): time speedup at each recall target, by graph" from `/api/overview` `curves`: HNSW violet, NSG gold, Vamana red (new tokens `--graph-*`, never a method colour; the dataviz palette check passes CVD separation and the normal-vision floor on the card surface), and SSD as a dashed red line. The generated sentence reads "On all three in-RAM graphs the speedup grows from 0.90 to 0.97 (from 0.92 on Vamana, out of range at 0.90) and peaks at 0.97 or 0.98; at 0.99 it falls." The parenthesis is added because Vamana has no point at 0.90. The SSD card has the new description and note, and its table is Target | Time speedup | Distances | Best other rule | vs. that rule | Verdict, with intervals inline ("1.28× [1.21–1.36]", "1.03× [1.003–1.17]").

**Live.** HNSW and NSG are resident (server: `--load` default `msmarco1m,msmarco1m_nsg`; any other graph takes one extra slot). The graph menu shows a ready / loading dot per entry; a search during any load waits and says "Waiting for <graph> to finish loading". In Time mode the path chart adds the saved replay of the same test query: dashed, lighter, hollow markers, legend "saved run · warm cache, this laptop, not a recorded result · recorded 2026-11-20". The band note and method stops quote both runs ("live 306 µs · saved 219 µs"); the hatched band stays on the live run. In Distances there is one line and "Saved and live runs do the same work." (checked: equal checkpoint distances). Typed text says "No saved run for typed queries."; SSD shows the saved whole-query totals in the method stops only. `DecisionStrip` lost its Results-only mode (equally spaced bars, after-stop boxes); Live's mode now labels a stop whose checkpoint has no score.

**Logo.** Three candidates are in `lib/logo.ts` (`beamStop`, `steppedBeam`, `nodeFan`; `LOGO_NAME` switches the logo in one line). Sheet: `$BUDGET_BEAM_DATA/app/shots/r3/logo-sheet.png` (written by the e2e). The full logos do not read at 12–14 px, so the nav brand uses `beamStop` (a query dot, a widening beam and a stop bar) and every small use (favicon, Swatch, Plot markers) uses its dot-less mark, a wedge into a stop bar. Plot draws it as a custom d3 symbol with the bar centred on the value (`beamSymbol`). Report figures are unchanged.

**Checks.**
- `make test-app`, `make test` and the production build pass. New server tests: `app/tests/test_engine_slots.py` (4a) and `test_overview_curves_copy_every_pareto_target` (3b).
- Full Chrome e2e on Nov 30 (`BUDGET_BEAM_DATA=$HOME/bb-data PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR=$HOME/bb-data/app/shots/r3`): 52 passed, 0 failed (2.4 min). The first full run had 4 failures, all fixed: a stop without a score was not labelled, a band-note regex, a K1-c test that reloaded to HNSW, and the store dropping a load attempt on an old-style server reply. The Impeccable detector found nothing on the changed files.
- Screenshots of every page at the three sizes are in `~/bb-data/app/shots/r3/` (`<page>_<w>x<h>.png`).
- Resident memory with HNSW and NSG loaded: 2,279 MiB (printed by the server).

**Remaining.** `app/README.md` and `docs/UI_CONTEXT.md` still describe the replay on Results, one engine at a time and the orange diamond; they were outside this task's file list.

## November 23, 2026 · Results group comparison wording

The group comparison for HNSW, NSG, Vamana and GIST1M now uses a short note about the plain-search baseline. The card keeps the recall target, the group context, and the matched fixed-ef explanation. The SSD storage note still comes from the export.

The production build and the Impeccable check passed. A DOM check loaded the saved exports for all four graphs at 0.95 and verified All and Hard in Time and Distances. The old paragraph was absent and the Budget Beam rows matched their records. Playwright discovered the three targeted tests. The macOS sandbox stopped the browser run before launch.

Run the targeted browser tests from regular macOS Terminal:

```sh
BUDGET_BEAM_DATA="$HOME/bb-data" APP_PORT=18772 PW_CHANNEL=chrome npm --prefix app/web run e2e -- -g 'Results: (.* wording|K1-c SSD replay)'
```

## November 22, 2026 · K1-c SSD frontend

November 22, 2026: K1-c is on main at 87f1614; after syncing, the full Chrome suite was run from regular macOS Terminal on Nov 22 and every test passed.

- **Results.** The shared graph picker includes “MS MARCO 1M · Vamana · SSD, real reads.” SSD group records, replays, and the published table follow the selected graph. Switching back to RAM clears the storage note and keeps the active groups response's note in the group comparison. The published table shows all seven unavailable sections with their reasons. The “Measured vs modelled” card copies both lines of the export's disk check, including the unpaired point-estimate description and the 20-of-21 result.
- **Live Search.** The cache check reads the active load's storage payload and shows median read, mean read, and median re-read times in ms. Load failures show the backend reason and clear the cache check. Results and Live keep the counted-distance path and label whole-query probe totals at the method stops. Live shows the response's timing note with the timed method table and labels the SSD search walk as untimed and in RAM.
- **Overview.** The shared picker highlights the active graph. The four headline graphs stay in their own table. The SSD rows appear below it with the separate-result note, even when SSD is selected. Load Test keeps its existing two choices.
- **Comparisons.** At 0.95 the SSD fixed-ef time ratio is 1.28× [1.21, 1.36]. The staged one-shot pair in `/api/overview.separate` is a win at 1.03× [1.003, 1.17]. The cap-48 pair in `groups.all.at_target.one_shot_chosen.pair_vs_budget_beam` is a tie at 1.006× [0.98, 1.03]. Each estimate uses its own run. The full SSD export reports Budget Beam out of range at 0.90 and 1.02× with no interval at 0.92.

**For Claude to investigate.** The SSD experiment's 0.99 best-other-rule pair is documented in K1.4 as Budget Beam vs one-shot, 0.97× [0.80, 1.16], tie. The current `/api/overview.separate` response supplies pairs at 0.95 and 0.97. Confirm where the frontend should read the 0.99 pair, including its rival, ratio, interval, and verdict. Results displays the API's availability state. The built bundle checked that the current response yields “Unavailable” at 0.99.

**Fixture-backed 0.99 check.** A separate run supplied the documented K1.4 pair in an intercepted Overview response. The built bundle rendered 0.97× [0.80, 1.16] with the tie verdict. The Playwright edge-target case also supplies this response for coverage.

**Verification.** The production build and `git diff --check` passed. The built-bundle DOM check passed for the delayed SSD replay, RAM group note and time axis, restored SSD note and totals, independent comparisons, seven unavailable sections, disk check, Overview separation, and Live's active-load probe. The prior Python suite (`./.venv/bin/python -m pytest tests app/tests demo/tests -q`) recorded 711 passed, 0 failed, 1 skipped.

**Chrome.** Sammarth's regular-Terminal run found that the Live test refilled the query box with the selected sample's exact text, which kept the sample selected. The test now enters “define seasickness symptoms” and uses that text in the expected `/api/search` request and response identity. The built-bundle fixture check verified the POST and the “Custom query” result. The full Playwright command rebuilt successfully, then the macOS sandbox guard stopped it before browser launch. Zero cases ran in that attempt. Playwright discovers five K1-c tests and 51 tests overall. The corrected full suite still needs a regular-Terminal run.

```sh
cd /Users/sammarth/Code/budget-beam
export BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR=/tmp/bb-k1-chrome
npm --prefix app/web run e2e -- -g 'K1-c' --trace retain-on-failure
npm --prefix app/web run e2e -- --trace retain-on-failure
```

**Checkout sync.** The managed checkout could not create `.git/index.lock`. The scoped commit uses temporary Git metadata. The original working files can be checked against the published commit before advancing the local branch from regular Terminal.

## November 21, 2026 · U5 closeout (Claude Code)

**Sync.** The original checkout was on `main` at `4d0a41d`. Its 12 uncommitted edits, with nothing staged or untracked, were byte-identical to `bf435e6`, file for file. A backup patch was saved, those paths were restored, and `main` was fast-forwarded to `bf435e6`. No other local work existed.

**Chrome, targeted** (regular macOS shell, not the Codex sandbox; `BUDGET_BEAM_DATA=~/bb-data PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR=/tmp/bb-u5-review-chrome`, `-g 'Load test: controls, legends and tables at presentation sizes' --trace retain-on-failure`): **1 passed** on the first run, with no fix needed. The radio locator (`group "Dataset"` › `radio "MS MARCO"`) resolves. The seven-minute wait for an "MS MARCO" button is gone. The test covers both datasets and both tabs at 1280×720, 1440×900 and 1920×1080. It checks the solid focus outline after Home/End on the tab, a 0s transition under reduced motion, that `.load-table` fits the viewport without inner scroll, and that no y-tick labels intersect. Inspected `/tmp/bb-u5-review-chrome/load-test-timetable-axis.png` (MS MARCO Timetable, 1440): the ticks 1 / 10 / 100 / 1,000 / 5,000 are separated, and the overload crosses and legend are clear.

An extra check used no fixture routes and the real backend with `~/bb-data`: a temporary spec (not committed) captured full-page shots of the 12 combinations into `/tmp/bb-u5-review-chrome/pages/`. Results: no sideways page scroll; tables at scrollWidth = clientWidth; minimum vertical gap between y-tick labels 14 px (MS MARCO Timetable), 18 px (GIST1M Timetable), 28 px and 62 px (N users). Each dataset opened its default stored run. Observations for Codex, with no change made: the GIST1M N-users axis labels only 5 and 10, so the top half has no tick label. The first `GET /api/loadtest/recorded` after a server start takes about 3.3 s (provenance of 72 files, then cached), so the Recorded timetable shows "Loading records…" for that time.

**For Claude items, resolved** (details in `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md` B3):

- *Quiet run 2 gaps.* All three were **never collected**: nothing is missing from the artifacts, and the export dropped nothing. The Nov 15 `loaded` step (`run_loaded`, made at `cedd3e7`, committed in `047b8d3`, same code today) wrote only mean, p50, p99 and `p99_spread`. Per-request latencies stayed in memory, no npz or log exists, the step had no overload rule, and it ran only fixed ef, Budget Beam and Budget Beam + load control. `loadtest_recorded.json` equals a fresh export. The values stay unavailable with their current reasons, and the page's single note is accurate.
- *Small live load run.* The backend is removed: the three `/api/loadtest/live*` routes now answer 404, along with `demo/loadlive.py`, the engine's job registry and busy guards (409 "busy: …"), `capabilities.loadtest_live`, `LOADTEST_LIVE`, the live-only view passthroughs and `loadtest_live_job_synthetic.json`. The real-load CLI `demo.realload` is kept. On a real msmarco1m engine, `/api/load`, `/api/query`, `/api/walk` and `/api/search` answer 200. The page tests' `**/api/loadtest/live**` abort route and the no-live-requests test remain as guards.
- *Default stored run.* The existing contract is enough: `GET /api/loadtest/runs` marks at most one `default: true` per experiment (latest complete by `started`), and none when no run is complete. API unchanged.

**Final verification on the committed tree.** `pytest app/tests demo/tests`: 129 passed. Production build passed. Full Chrome suite `npm --prefix app/web run e2e` (same environment): **46 passed, 0 failed, 0 skipped** in 2.8 min.

## November 21, 2026 · U5 review fixes

- **Results.** The right-hand group comparison drops the document icon and record popovers. Status reasons and any supplied recall ranges appear once on their rows. The ranking, values, tuned info controls and matched replay reference stay in place.
- **Live Search.** Random sample draws uniformly by position from the full membership of the selected difficulty at the active graph and target. No filter uses `groups.all.members`. Sparse IDs outside the curated list appear as temporary options. Random fills the draft and keeps the filter. Search submits. Empty or unavailable memberships disable Random with a visible reason.
- **Load Test.** Each dataset opens its `default: true` stored run. A missing default or an unavailable run leaves the recorded timetable usable. The header Load control drives Capacity recall and timetable measurements. N users has its own user-count control. The stored source reads “this laptop, real load” and retains the busy-machine qualification when applicable. Settings and timetable copy are shorter. Load control's recall stays in its own column beside the centered equal-recall capacity explanation. GIST1M's skipped tuned one-shot is omitted only from Capacity. Overload marks and the MS MARCO light-load p99 comparison remain visible.
- **Recorded timetable.** The table uses the saved p99 range and three short methods lines. In `demo/fixtures/loadtest_recorded.json`, all 72 points across four graphs have null p95 and overload with the reason “not recorded”. Both one-shot series are empty for each graph. A single note explains these omissions. The small live run and its frontend job handling are gone. A page test guards against live-job requests on entry and dataset switches.

**Verification.** The production build and `git diff --check` passed. Playwright's role engine on the rendered DOM found Dataset as a group with the radios “MS MARCO” and “GIST1M”. Fixture-backed DOM checks exercised the updated Results, Live Search and Load Test flows. The prior symlog spacing code is intact. A separate render of the built chart SVGs found no tick-label overlaps across both datasets and tabs at widths for 1280×720, 1440×900 and 1920×1080. Inspected the fresh MS MARCO Timetable chart image at `/tmp/bb-u5-review-dom/load-test-timetable-axis.png`. This render measures chart labels. Chrome still needs to verify the full page, table fit, actual tick rectangles, visible keyboard focus and reduced motion at all three viewports.

The macOS seatbelt guard stopped the targeted and full Chrome runs before launch. Playwright discovered 46 tests, with zero executed in this session. Run both commands in regular macOS Terminal. The targeted test saves the browser timetable screenshot to `/tmp/bb-u5-review-chrome/load-test-timetable-axis.png`.

```sh
cd /Users/sammarth/Code/budget-beam
export BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR=/tmp/bb-u5-review-chrome
npm --prefix app/web run e2e -- -g 'Load test: controls, legends and tables at presentation sizes'
npm --prefix app/web run e2e
```

The workspace sandbox also denied creation of `.git/index.lock`. The original checkout needs to be synchronized with the published commit from regular Terminal.

### For Claude

- Check whether original quiet-run artifacts can supply p95, overload or one-shot rows. `demo/loadrec.py`, `demo/fixtures/loadtest_recorded.json` and `GET /api/loadtest/recorded` show the gaps in the current record. If the original artifacts contain the measurements, document that recovery and its provenance. Any new benchmark needs its own record and label.
- Review the now-unused live-load routes, job registry, runner and backend tests for cleanup. Inspected `app/server/main.py`, `app/server/engine.py` and `app/tests/test_loadtest_server.py` for `POST /api/loadtest/live`, `GET /api/loadtest/live/{job}` and `POST /api/loadtest/live/{job}/stop`. Check `demo/loadlive.py` and the engine's busy-job guards when evaluating cleanup so Live Search's `/api/query`, `/api/search`, `/api/walk` and `/api/load` keep working.
- Assess whether the existing default contract is sufficient for a selector-free page. `demo/loadview.py` marks the latest complete run per experiment in `GET /api/loadtest/runs`. The UI fetches that row via `GET /api/loadtest/runs/{exp}/{run_id}`. It shows an empty state when no row is marked default. The two stored run fixtures were used to verify the display.

## November 21, 2026 · U5 Load Test

Built `/load-test` on B2 main `1a27ae4`. The dataset switch opens the default stored HNSW run. Capacity and ratio come from the response, and the recall column follows the selected timetable load. Load control shows its comparability reason. The Timetable and N users tabs each have a chart, selectors and a measurements table. Cross markers and repeat counts identify overload. Quiet run 2 follows the dataset selection. The small live timetable starts on button press and retains its job identity when the dataset changes.

The production build passed. A DOM check of the built bundle with intercepted fixture responses confirmed 22,510 requests/s and 1.588× for MS MARCO, 2,100 requests/s and 1.156× for GIST1M, and the MS MARCO load-0.5 p99 values of 0.71 ms for tuned one-shot, 1.05 ms for Budget Beam and 0.69 ms for fixed ef. It also exercised the load and user-count controls, GIST's skipped tuned row, overload, and a simulated live start, poll, dataset switch and stop. No real timed benchmark ran.

Sammarth confirmed that all 49 Chrome tests passed in 3.1 minutes on commit `979a821`.

```sh
cd /Users/sammarth/Code/budget-beam
BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 npm --prefix app/web run e2e
```

### Load Test latency axis follow-up

The latency plots now space round millisecond labels in symlog coordinates. The change preserves the scale, measured points and overload markers. The existing layout test checks the rendered y-axis label bounds for both datasets and chart tabs at all three presentation sizes and saves `load-test-timetable-axis.png`.

The updated production build passed and Playwright discovered 49 tests. A separate SVG render of the built p99 charts found no overlapping label bounds in the 12 dataset, tab and width combinations. The refreshed MS MARCO Timetable chart was inspected at 1440-pixel viewport width. The macOS seatbelt guard stopped the updated Chrome layout test before launch. To run that test from regular macOS Terminal, add `-- -g 'Load test: controls, legends and tables at presentation sizes'` to the command above.

## November 21, 2026 · Every method kept, same-night tuned pairs, live time label (Claude Code)

Sammarth assigned this task to Claude Code, backend and UI. It starts from `41ba92c`, which equalled `origin/main` on a clean tree. The backend part is in `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md` (R2.4): the groups files now list every method at every target, group all carries `pair_vs_budget_beam` for the two tuned one-shots, and every representative is a member of its group.

**Results.**
- **Group comparison status rows.** A tuned rule with no timed row, or no rule, now appears after the numeric rows with its plain reason on the row, in the same list as the other status rows. Examples: MS MARCO HNSW 0.97 "One-shot, best tuned variant · tuned · Not timed (rule on the at32 grid)"; NSG 0.99 and Vamana 0.90 "Unavailable · no rule chosen at this target"; GIST1M 0.95 and 0.97 "Not timed (rule on the at48 grid)". Fixed ef (matched) without a match shows "Unavailable · " and the match's reason. A measure that an otherwise available record lacks (the oracle's time) keeps its short status word, and out-of-range rows keep their heading and come last. Every row keeps its Details control.
- **Tuning notes.** The notes of the best tuned one-shot and the one-shot at its per-target cap quote `groups.all.at_target[method].pair_vs_budget_beam` at every graph and target, in the active Time / Distances mode, from Budget Beam's side, with the verdict and direction from the record. Examples at MS MARCO HNSW: 0.95 Time "Timed on the same night as Budget Beam, the two are level: 1.00× (0.97–1.03)."; 0.95 Distances "Budget Beam needs 1.05× fewer distances (1.01–1.08) on the same night."; 0.90 Time "Budget Beam is slower on the same night: 0.98× (0.96–0.99), the one-shot’s time over Budget Beam’s." A win reads "Budget Beam is 1.05× faster (1.01–1.13) on the same night." The ratio is shown as recorded (the one-shot's cost over Budget Beam's) and never inverted. Where the pair is null the note gives its reason, for example "No same-night pair with Budget Beam at this target: not timed (rule on the at32 grid)." Notes on other groups read the same all-queries pair. The hard-coded 0.95 sentence (`lib/tuning.ts` LEVEL) and the "ratio isn't in the app's data" fallback are gone. The Details popover names the pair record of the active mode with its `made_at`, `committed_in` and date. The one-shot at cap 256 has no same-night pair record and keeps only "Settings chosen per target on calibration queries."
- **Default query.** A representative is used whenever the group has one, since it is always a member now. The first-member fallback is only for groups without one (All at NSG 0.99, Vamana 0.90, GIST1M 0.98 and 0.99), and its note gives `representative_reason` when the file has one. MS MARCO HNSW Easy at 0.99 opens on its representative #3853, with "How the representative was chosen".

**Live Search.**
- **Band note.** The time part now reads "76% more time (live, this laptop)" instead of "on this laptop", and an info button "About the live time" explains it is the live probe made just now, that live timings vary with machine load, and that the saved timing on Results is measured the same way when its replay was made, so the two can differ. No number changed. Results keeps "on this laptop" for its saved timing.
- **Method table.** The tuned notes use the same pair sentences as Results, for the shown graph and target, in the active mode.

**Tests.** Updated: tuned notes (both modes, best and chosen at 0.95, 0.90 loss and tie, 0.97 and 0.98 reasons, Details record), status rows (inline reasons at msmarco1m 0.98, GIST1M 0.95 and 0.99, Vamana 0.90, NSG 0.99, msmarco1m 0.97, every method listed), the default query (Easy at 0.99 opens on #3853), the Live band note (label and info note in both modes), the Live tuning note in Distances, and the absent-record row.

**Checks.**
- `make test` 525 passed, 1 skipped. `pytest tests app/tests demo/tests` 630 passed, 1 skipped. The production build passed (`tsc` clean).
- First full Chrome run: 39 passed and 2 failed. One test matched lowercase "unavailable" against the new inline "Unavailable · …" reason. The other hovered the cap-256 tuning note right after another tooltip and none opened within 5 s; it now uses keyboard focus, like the best-note check. Both passed on a rerun.
- The inline reason first used `<small>`, about 10 px, below the app's three text sizes. It now uses the row's 13 px size.
- Final full run: **41 of 41 passed** in 3.5 min on regular Chrome from Claude Code's shell: `BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR="$HOME/bb-data/app/shots/r2-final" npm --prefix app/web run e2e -- --trace retain-on-failure`. The overlap tests cover 1280×720, 1440×900 and 1920×1080. The tuned-notes test runs at all three sizes under reduced motion and checks for no running animations. Tooltips and Details popovers are opened and dismissed by keyboard with visible focus.
- Screenshots are in `~/bb-data/app/shots/r2-final/`.
- Not changed: the Results "Method stops" legend and the published comparison still read the export (`/data/<exp>.json`). At MS MARCO HNSW 0.97 they show "unavailable: not run live (grid at32)" and "Not timed (grid at32)" in the export's own words, and the export was not regenerated.

## November 21, 2026 · Overview records, default replay query, band note (Claude Code)

- **Overview.** At Sammarth's request, the headline table no longer has record popovers: no ⓘ, file paths or commits. The values are unchanged.
- **Default replay query.** Results always opens a query for an available group. It uses the group's representative when that is a member, otherwise its first member by test index. A note says so: "This group has no representative query at this target, so it opens on its first member by test index."
  - Before, these cases opened empty: MS MARCO HNSW Easy at 0.99 (its representative #3474 is not a member), and All at NSG 0.99, Vamana 0.90 and GIST1M 0.98 and 0.99 (no matched typical pick). Each was found by sweeping every graph, target and group.
  - Unavailable and empty groups still say why.
- **Band note above each search path.** On Results and Live, the note shows the time difference whenever both instrumented times exist, in either mode, labelled "on this laptop". It also shows the counted-distance difference and both recalls, for example "76% more time on this laptop · 61% more distances · recall 1.0 vs 0.5 (0.5 higher)". The time comes from the same per-query times the Time chart draws (`probe…total_us`). When a time is missing, only distances and recall are shown.
- **Tests.**
  - New: the default-member fallback, and the Live band note in both modes.
  - Updated: the Overview test (no buttons, no `.json` paths) and the invalid-representative test, which now expects the first member.
  - Made the strip label check atomic. A resize between two reads failed it once.
  - Full Chrome suite: **41 of 41 passed** (`PW_CHANNEL=chrome APP_PORT=18772`, screenshots in `~/bb-data/app/shots/r2-live/`).

## November 21, 2026 · Live refresh, Difficulty membership, λ after-stop bars, one ranked comparison (Claude Code)

Sammarth assigned this UI follow-up to Claude Code. It edits only `app/web/`, `app/README.md` and `docs/UI_HANDOFF.md`. It starts from `44178a3`, which equalled `origin/main` on a clean tree. That commit's regular-Terminal Chrome run reported 34 passed and 2 failed (details in the section below).

**Live Search.**
- **Target refresh.** After a completed search, changing the target reruns the same submitted query, whether a test query or typed text. Ranked results, Search walk, the path card and the method table stay mounted and open. Each keeps its method choice when the new answer still has that method, and the page keeps its scroll position. Each card shows a small "Updating · showing 0.95" chip and dims slightly. A screen-reader status names both targets. The old answer stays on screen, labelled with its own target, until the response for the new target arrives. The walk then keeps the previous walk dimmed, with an "Updating the search walk" status, until its own walk for the new target loads.
- **Stale answers.** Answers are stored by (graph, target, query). Only the active key is shown, so an answer for a target the user has already left never appears. A queued request whose target is no longer wanted by its turn is dropped unsent, through a `stillWanted` callback in `store.ask`. Returning to an answered target shows the cached answer without a request. An empty page, an unsent selection and an edited draft never search on a target change.
- **Difficulty.** After a successful test-query search, including Random and IDs typed in the box, Difficulty follows `bb.groups/1` membership at the active graph and target:
  - the current category, if the query is a member;
  - otherwise the first member category in display order (Hard, Later stop, More work or lower recall, Easy, Typical savings);
  - otherwise No filter.

  Typed text uses No filter. Setting Difficulty this way searches nothing and keeps the submitted ID, which appears as a temporary sample option when it is not in the category's curated list.
- **Passages.** Each ranked and exact row reserves a 16 px chevron column, empty when there is nothing to expand. Short and long passages therefore start at the same x. Each passage still appears once, and long ones expand with Enter or Space.

**Results.**
- **λ chart.** Right after Budget Beam's stop (the first `0` in `decisions[t]`), the chart draws up to three dashed, unfilled outlines from `checkpoints.best`, labelled "After stop · not evaluated" below the baseline. The label is right-aligned near the end of the grid. Null scores and the final `-` are skipped. The evaluated bars and the stop bar keep their solid fills, and a score of zero or below still gets a visible stub. Spacing stays uniform, checkpoint numbers stay hidden and the λ line is kept. `data-after` on the strip lists the indices drawn. For #2193 at 0.95 on MS MARCO HNSW: stop 11, after-stop bars 12, 13 and 14.
- **Group comparison (right-hand chart).** Every group now has one list of numeric rows, sorted by decreasing raw ratio for Time or Distances. Exact ties keep `targets[t].methods` order. The separate "Tuned per target" section is gone. The raw "Record for …" button is replaced by a "Details for …" control (file icon) on every row. It shows the source record and its `made_at` commit and date, the reference record, and, for the best tuned one-shot, the same-night pair record with its commit, commit-of-record and date from the export. Tuned rows show "· tuned" with a subtle info button. Its tooltip says "Settings chosen per target on calibration queries."
- **Best tuned one-shot note.** Where the export lists a found `tuned_caps_timed_best` source and the row is timed, the note adds the pair sentence. The ratio is quoted for `results/msmarco1m/tuned/caps_timed/v1_vs_one_shot_best_0.95_seconds.json` only: "Timed on the same night as Budget Beam, the two are level: 1.00× (0.97–1.03)." It is followed by the population and target. Where no timed pair exists, the note says "No same-night pair with Budget Beam at this target." The same note appears in the Live method table, now scoped to the shown graph and target. Unavailable and out-of-range rows still follow the numeric rows, keep their plain reasons, and list out-of-range last.
- **Tooltip and keyboard focus.** Radix closes a tooltip when an ancestor of its trigger scrolls. Keyboard focus on an off-screen trigger scrolls it into view, so the tooltip used to close immediately. `Tip` now ignores a close in the first 400 ms after focus, unless the close comes from Escape.

**Data gaps (for Claude, not filed: `docs/CLAUDE_UI_DATA_REQUESTS.md` is outside this task's paths).**
- The export's `recorded.rows[one_shot_best]` names the same-night pair record (`sources[kind = tuned_caps_timed_best]`) but not its `ratio` or `verdict`. Cells with a timed pair but no quoted value say "A same-night timed pair with Budget Beam is recorded at this target; its ratio is not in the app’s data." These cells are MS MARCO HNSW 0.90 and 0.92, NSG 0.90–0.97, Vamana 0.92–0.97, and GIST1M 0.90 and 0.92. Needed: `pair: {record, ratio, verdict}` on that row.
- `groups/msmarco1m.json` has no `one_shot_best` row at 0.97: it is absent from `targets["0.97"].methods`. The export lists it as "not timed (grid at32)". The Results group chart therefore omits that method at 0.97, while the published comparison shows it. The same applies to NSG 0.99, Vamana 0.90 and GIST1M 0.95–0.99. Expected: a row with status `not_timed` and the reason, as at 0.98.

**Tests.**
- Fixed the two failing tests:
  - the unavailable-methods test now targets the "Details for …" control and keeps the Space, reason and Escape checks;
  - the delayed-curated test asserts the on-screen wording "knob chosen on calibration queries" and checks that "half-A" never appears.
- New tests:
  - **target refresh:** in-place, delayed 0.97 and 0.98 answers; the stale 0.97 answer is never shown; cards keep the same DOM nodes, open state, method choice and scroll position; cache reuse with no request; an edited draft makes no request;
  - **Difficulty membership:** No filter to Hard for #2193; kept on the target change; a Later-stop member stays in Later stop; typed text goes to No filter; exactly one request per search;
  - **passage alignment:** ranked and exact lists at all three sizes; keyboard expansion;
  - **λ after-stop bars:** #2193, plus an edited replay with a null score and a stop next to the final `-`;
  - **unified ranking:** at three sizes for All and Hard in both modes, with tuned notes, pair wording at 0.95 / 0.98 / 0.90 and Details provenance.
- Updated tests: the Live tuning-note text, the random draw's Difficulty after the search, and the strip's text marks.

**Checks.**
- The production build passed.
- First full Chrome run (regular Chrome, `PW_CHANNEL=chrome APP_PORT=18772`): 39 passed and 1 failed. The failure was the tooltip scroll-close above, on the first focus at 1280×720. After the `Tip` fix, the tooltip tests passed twice in a row.
- Final full run: **40 of 40 passed** in 2.9 min, on regular Chrome from Claude Code’s shell. The command was `BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR="$HOME/bb-data/app/shots/r2-live" npm --prefix app/web run e2e -- --trace retain-on-failure`. Afterwards the refresh test gained one screenshot line (`live_updating.png`) and passed again on its own.
- The overlap tests cover 1280×720, 1440×900 and 1920×1080. The ranked-list test runs under reduced motion and asserts no running animations in the card.
- Screenshots are in `~/bb-data/app/shots/r2-live/`: `results.png`, `results_hard.png`, `results_full.png`, `results_out_of_range.png`, `live.png`, `live_full.png`, `live_updating.png`, `live_walk_searching.png`, `live_walk_2193.png`, `overview.png` and `load-test.png`.
- No unresolved UI issue was found. The data gaps above are open.

## November 21, 2026 · Round 2 follow-up

Live Search uses the ordered `bb.curated/1` IDs for the active graph, target and category, including Later stop. A 404 restores the category’s full member list and displays “Curated samples unavailable.” Random draws from the active target’s full test-query population. A draw outside the curated list appears as a temporary option and submits by test ID when Search is pressed. The selected category stays in place.

Each Search walk panel shows the last applicable snapshot from its own run. Provisional IDs use hollow rings at the shared projected positions. Final triangles mark the returned true neighbours using `within_kth`. Each panel freezes at its own stop. Older payloads show the returned list at the stop. The walk opens at the final expansion, including under reduced motion.

Tuned rows have method-specific info buttons in the Live table and in place of the stars in the Results All queries comparison. The best tuned one-shot note cites the same-night quiet-machine tie on MS MARCO HNSW at exactly 0.95 mean recall over all 2,500 test queries, 1.00× (0.97–1.03). The Results λ strip uses equally spaced bars through the first stop decision. A run that reaches the terminal checkpoint shows its stop there without a decision bar.

**Follow-up checks.** The production build passed. The Python suite reported 614 passed and one skipped. The latest backend served the same R2.3 snapshots as the fixture. A built-UI DOM check against that backend verified curated order and unique IDs for all six lists, Hard starting with #2193, and a forced draw of #2502 outside the curated list that submitted successfully with Hard still selected. The DOM checks also exercised the 404 fallback and tuning-note focus. Canvas rendering verified provisional marker positions and rewind, fixed ef (matched) at step 107 with 5/10 at L 100, and Budget Beam at step 194 with 10/10 at L 192. Both methods’ full final rankings matched their live ranked lists. The Results SVG had 12 bars through the stop in both modes at widths representative of 1280×720, 1440×900 and 1920×1080. A terminal-stop fixture had 18 bars and a stop marker at checkpoint 19.

**Chrome.** This follow-up was committed as `44178a3`. Sammarth's regular-Terminal Chrome run at `44178a3` discovered 36 tests: 34 passed and 2 failed. The failures were "Results: unavailable methods keep their reasons and out-of-range methods come last", where `row.getByRole("button")` matched both the tuning note and the details control, and "Live search: delayed curated lists follow the active target and graph", which expected the raw "half-A knob" text. Both are fixed in the section above.

**Git.** Committed and pushed as `44178a3`.

## November 20, 2026 · UI review after 722c8ae

Tuned stars now use muted grey. The Results replay decision strip uses an independent, evenly spaced Checkpoint axis. Its caption aligns with the card’s content, and the price line and stop marker remain visible. Each bar shows the supplied best score for one checkpoint. The payload still lacks the executed model-call grouping needed to show separate bars by horizon. The Live walk paints true-neighbour triangles and keeps the stop squares. Ranked results still include every returned item.

The supplied regular-Terminal Chrome run on `722c8ae` reported **31 passed and 2 failed**. The Results trace showed checkpoint bars even though the old selector matched zero elements. The test now counts the labelled SVG lines directly. The Live trace showed the scrolled card passing behind the sticky header. The test resets to the top after each resize and waits for layout before running the original overlap assertion at 1280×720, 1440×900 and 1920×1080.

The production build passed. A fixture-backed DOM check inspected the new SVG at widths representative of all three presentation sizes. It verified 12 equally spaced evaluated checkpoint bars in both Time and Distances for MS MARCO HNSW, target 0.95, query #2193. Canvas checks verified the true-neighbour fills at steps 108 and 194 and after scrubbing back. Both the targeted Chrome rerun and the full suite stopped at the macOS sandbox guard before browser launch. The resized Live overlap and visible presentation layouts still need Chrome verification.

```sh
cd /Users/sammarth/Code/budget-beam
export BUDGET_BEAM_DATA="$HOME/bb-data" APP_PORT=18772 PW_CHANNEL=chrome
export APP_SHOTS_DIR="$HOME/bb-data/app/shots/review-followup"
npm --prefix app/web run e2e -- -g 'Results: source fields|Live search: Hard walk' --trace retain-on-failure
npm --prefix app/web run e2e -- --trace retain-on-failure
```

## November 20, 2026 · Final Step 5 polish

Live opens with an empty draft. Choose the graph, target and category, select a sample or enter a query, then submit with Search or Enter. Sample IDs remain distinct when their texts match. Ranked and exact passages expand in place. The walk loads on disclosure. At each stop it marks the complete returned list, using triangles for true neighbours and circles for misses. Closely projected symbols have leader lines.

All queries ranks every numeric group row by the raw active ratio, preserving source order for ties. Stars identify tuned methods. Other groups retain their ordering and cost/recall descriptions. The category tooltips and Info guide share definitions. The shared decision strip marks the reached decision checkpoints on the original path scale. Overview keeps the headline table and its short comparison explanation. The four-page rail retains Load Test. Old Lab links open Overview.

**Checks.** The production build passed. The app and demo Python suites passed 80 tests. Fixture-backed production DOM checks covered explicit Live submission, ranked results, walk requests and failures, saved and unavailable GIST replays, and 288 Results views with 2,076 numeric rows and 246 paths. An isolated empty replay store returned a real 404 for GIST descriptor #2. The complete local GIST store has every test member. The browser test uses a group fixture with an absent member filename to exercise a real server 404 without changing saved records.

The Canvas painter rendered MS MARCO HNSW #2193 at expansions 108 and 194. The checked marker fills agree with all ten returned IDs and their tie-aware flags on both methods. The offscreen renderings are `/private/tmp/bb-canvas-check/searching.png` and `/private/tmp/bb-canvas-check/finished.png`.

Playwright discovered 33 cases. The full suite stopped at the macOS seatbelt guard before any browser launched. Chrome layout, keyboard and tooltip interaction, reduced motion, live network assertions and page captures remain pending in regular macOS Terminal.

```sh
cd /Users/sammarth/Code/budget-beam
BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR="$HOME/bb-data/app/shots/final-polish" npm --prefix app/web run e2e -- --trace retain-on-failure
```

That run writes `live.png`, `live_walk_searching.png`, `live_walk_2193.png`, `results.png` and `overview.png` in the selected screenshots directory.

### For Claude

- **MS MARCO HNSW, target 0.95, test query #2193, Budget Beam and fixed ef (matched).** The walk needs the returned candidate IDs at each converged stage, linked to the supplied expansion boundary, and their projected positions. The current fixture contains stage-end counts and final identities only. The UI shows “Checkpoint results unavailable” during search.
- **Same graph, target and query, Results and Live decision strips.** Stage boundaries are available through the per-checkpoint decisions and measured coordinates. The Budget Beam stop reports 15 model calls. The records supply best scores and per-horizon scores, but lack the mapping of executed model calls to horizons within each stage. Only the checkpoint boundaries are marked.

## November 20, 2026 · Round 2 Step 5 · Live Search

On Live Search, choose MS MARCO HNSW, target 0.95 and Hard. The sample text “define seasickness” fills the search box for test query #2193. Editing the box hides the previous answer until submission. The ranked list, walk comparison and path markers have independent method controls. The walk loads on opening and starts at the last expansion. The slider moves both searches on the projection supplied for that pair. Final hit symbols use the returned tie-aware flags. Intermediate hit counts come directly from the expansions.

| #2193 at stop | Expansion | Distances | Hits |
| --- | ---: | ---: | ---: |
| Budget Beam | 194 | 3,517 | 10/10 |
| fixed ef (matched) | 107 | 2,183 | 5/10 |

All 2,500 GIST1M replay filenames match the test-query membership. The existing loader requests every selected member and checks its identity. On a 404 it uses the same ID in the export if present. The revised browser test explicitly serves a 404 for both fallback cases.

**Step 5 verification.** TypeScript and the Vite production build passed. Five synthetic walk tests and three focused server tests passed. Fixture-backed DOM checks ran the built bundle and exercised sample selection, ranked disclosure and method state, lazy walk GET and POST, a wrong method pair, and a walk refusal alongside a valid answer. They checked steps 0, 1, 108 and 194 and the shared ring coordinates passed to Canvas. A separate DOM check loaded GIST descriptor #1 outside the saved examples, used #74’s export fallback, and kept the group comparison visible for missing #2. The Canvas check recorded drawing operations without painting pixels.

Playwright discovered 31 tests. The full Step 5 command stopped at the macOS seatbelt guard before launch, with zero browser assertions. Native focus, layout and painting at 1280×720, 1440×900 and 1920×1080, reduced motion and the new screenshot await the regular-Terminal run. The Hard walk case saves `live_walk_2193.png` at 1920×1080.

```sh
BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR="$HOME/bb-data/app/shots/r2-live" npm --prefix app/web run e2e -- --trace retain-on-failure
```

The original checkout refused `.git/index.lock`. Step 5 uses a separate checkout of the same main revision for the path-scoped commit and push.

## November 20, 2026 · Step 3 closeout · Live Search picker and ranked results

Regular macOS Chrome on `83dfa37` reported 28 passes and one failure. Every Results and Overview check passed. The retained trace confirms that the Hard Live Search test reached the exact “Sample” lookup after the matched note, Escape and focus-return assertions passed. The lookup waited for the test’s seven-minute timeout.

The Live Search Sample select now has a standalone label linked by ID. The Hard test still uses the exact label, gives selection five seconds, and verifies that #1624 becomes the selected query. Ranked results start collapsed for each query or target. The disclosure is keyboard operable and preserves the selected method while closed.

The production build and a fixture-backed DOM check passed. The DOM check verified the label association, selection of #1624, switching the ranked method, and opening, closing, and resetting the ranked results. The macOS seatbelt guard stopped the targeted Chrome command before launch. Sammarth subsequently confirmed **29/29 Playwright tests passed** at commit `13dfe03` in regular macOS Chrome, completing Step 4.

## November 20, 2026 · Step 3 follow-up · Ranked group records and keyboard fixes

The right Results chart ranks the active group's numeric `at_target[method][mode].ratio` values in descending order. Exact ties keep `targets[t].methods` order. For MS MARCO HNSW at 0.95 on All, One-shot best and Budget Beam both display 1.33× in Time. Their raw ratios are approximately 1.333403 and 1.331042, respectively. On Hard, plain fixed ef ranks first in Time at 1×. Budget Beam shows a 0.565× loss with mean recalls of 0.785 and 0.626. The source and reference are available on each plotted record.

Methods without an estimate keep their supplied status and reason. “Out of range” groups the affected methods at the bottom of the list. The info controls include the full recorded recall ranges. GIST1M at 0.99 has no numeric rows, so its comparison omits the axis. The replay-reference footer explains the single matched list size and the separate reference in each group record.

**Chrome failure report from `481c47d`.** The regular-Terminal suite recorded 22 passes and five failures. Escape left the source popover, both generations of the Results match note, and the Live ranked-list match note open. The shared note popover now focuses its content and handles Escape on the trigger and the dialog. Closing it by keyboard returns focus to its trigger. The fifth failure was the Overview column-header lookup. Its header cells now explicitly declare column scope. The tests still check keyboard focus, visible wording and source provenance.

**Verification of this revision.** The production build passed. Four focused read-only server tests passed. A production-bundle DOM check against `--no-live` verified ranked order and method coverage in 288 views across four graphs, including 2,076 numeric ratio and recall entries and 246 replay paths. Additional DOM checks passed for both wording generations, Escape and focus return on the matching note, missing intervals, empty groups, GIST saved and missing replays, delayed response isolation and Overview provenance. These checks used supplied element sizes.

**Historical sandbox attempt.** The macOS guard stopped this run before launch. Sammarth confirmed the subsequent Step 4 run at `13dfe03` passed 29/29 tests in regular macOS Chrome.

## November 20, 2026 · Round 2 Step 3 · Results and Overview

Results opens on All. Graph, target and group select the population. The searchable member picker and Random select a query by its test index. Its saved path, method stops, hatched work comparison and decision strip appear before the group chart when the cards stack. Time / Distances selects the measure for both charts and for the published comparison below.

The local All groups omit `representative`. Sammarth confirmed the compatibility rule during implementation. When that field is absent on All, use the export’s Typical pick if it belongs to All. An invalid representative, or a group without an eligible pick, leaves the picker ready. MS MARCO HNSW at 0.95 opens on 2,500 queries and #711. Hard opens on 101 queries and #2193, “define seasickness”.

| Display | Source and check |
| --- | --- |
| Query choices and text | `targets[t].groups[g].members`, `representative.test_index`, and `query_text[String(test_index)]`. GIST1M uses the descriptor ID. The historical draws and their seed are documented separately in the Results info control. |
| Query path and decisions | The identity-checked replay supplies `path`, `checkpoints`, `rules[t]`, `decisions[t]` and `probe`. A 404 can use the same export query. At #2193 the counted Budget Beam stop is L 192, 3,517 distances, recall 1.0. The fixed ef (matched) stop is L 100, 2,183 distances, recall 0.5. Fixed ef is matched to Budget Beam's recall on these same test queries. The time markers use each method’s `probe.targets[t][method].total_us` on this laptop, warm cache. |
| Group comparison | Target method order. Each `at_target[method][time or dist]` supplies the ratio, interval, verdict and both achieved recalls. Row info identifies `source.record` and `denominator.record`. All’s Budget Beam time is 1.33× (1.25–1.40). Hard’s is 0.565× (0.53–0.60), with method recall 0.785 and reference recall 0.626. Missing metrics keep their reason. |
| Published and Overview | Results reads `targets[t].recorded.rows` and `recorded.authors` for the whole benchmark. Overview reads `time_speedup`, `dist_speedup_vs_fixed` and `vs_rule.ratio` from `/api/overview`. Each target’s info button carries both source records, dates and commits. |

The R2.2.1 display adapter handles older rule, status and population text. The matching note is available beside matched labels. Live Search received the wording correction only.

**Verification.** TypeScript and the Vite production build passed. Four focused server tests passed for read-only groups and replays, Overview record copying and live-off behavior. A DOM harness ran the production bundle against the real `--no-live` server. Across four graphs, six targets, six groups and both modes it checked 288 views, 2,076 available ratio/recall displays and 246 path/decision-strip views. Separate DOM checks exercised legacy and current wording in popovers, unsaved members, Random, marker selection, GIST1M fallback, missing replays, wrong identity, missing probe, absent interval, empty group, a delayed response and Overview provenance. These checks supplied element widths. The Impeccable detector returned no findings.

**Historical sandbox attempt.** The macOS guard stopped this run before launch. Sammarth confirmed the subsequent Step 4 run at `13dfe03` passed 29/29 tests in regular macOS Chrome.

The original checkout’s Git metadata is read-only in this session (`.git/index.lock: Operation not permitted`). The scoped commit uses a separate checkout of the same main revision.

## November 20 · Results group charts

Both charts use the selected group at the selected target. The left plots achieved recall and mean distances. The right plots counted distance ratios and paired intervals against the population-matched fixed ef. The published record follows below. A missing groups file retains the legacy replay view. The production build passed. The running MS MARCO HNSW server at 0.95 returned All 2,500, Hard 101 and more work or lower recall 440. DOM verification and the browser limitation are recorded below.

## November 20 · Live Search and review closeout

Live Search accepts a held-out ID or capability-gated custom text. The optional difficulty filter uses exported member IDs, and the sample list identifies saved paths and displays query text as it becomes available. The ranked list opens on Budget Beam, with a method switcher, independent tie-aware and exact-list flags, passage previews and an exact vector reference. The path, decisions and method table follow. Each response must match the requested graph, target and held-out ID or normalized text digest.

The band reports counted work and recall independently. The Overview footer carries the tuned-per-target time claim. The published method labels wrap. The demo sequence and U2 backlog are updated in UI_CONTEXT.md and UI_REDESIGN.md. Historical Milestone A verification is recorded below.

The production bundle ran in a DOM harness against the server for all four graphs, six targets and five groups (120 views). Additional checks covered the six legacy count cases, synthetic empty and overlapping groups, the unavailable Vamana match and a wrong query identity. Live Hard samples #2193 and #1624, method switching and the Wisconsin text query passed. DOM checks used supplied element widths.

The production build passed, the Python suite finished with 577 passed and one skipped, and Playwright discovered 18 tests. **Browser layout and new screenshots remain unverified.** The sandbox disallows a native GUI launch, Computer Use denied regular Terminal and Chrome access, and the in-app browser host was unavailable. For the next regular Terminal run, use the app guide with a separate screenshot directory, for example `APP_SHOTS_DIR=/tmp/bb-group-ui-shots`. Keep the replay baselines in `~/bb-data/app/shots/results-a/`.

Updated November 19, 2026. This is the shared working note for Codex and Claude. At each UI milestone, record what changed, how it was checked, what remains, and the corresponding branch or commit.

## Milestone A · Results replay and published comparison

November 19, 2026, uncommitted on `main` at `b2a88b9`, on top of the applied Step 2 work. The later macOS Terminal run **passed all 16 Step 2 browser tests in 1.2 minutes**, including Live Search, with installed Chrome and port 18772. That run predates milestone A.

Results defaults to All queries with the typical saved pick, followed by the existing fallback through available curated picks and then the first saved query. Changing graph, target or group opens the resolved example and its decision strip. Missing replays have an explicit empty state. The All controls still expose individual saved paths, seeded draws and the curated overlay. The two-method counted means are available under **Whole-population averages**.

The selector and group summary now form a compact Results header aligned with the replay title. A single divider separates the header from the two charts. **Whole-population averages** stays in the header. **How this example was chosen** sits below the plots, freeing space above the full-size path chart and 92 px decision strip. At 1,260 px of available content width, the example is on the left and the benchmark has at least 722 px on the right for its five columns. At narrower widths the benchmark follows the replay. The benchmark identifies its own population, recall target, mode and reference. Count precedence, null handling, representative selection and the request for an identifiable empty-group contract are in [Claude review](CLAUDE_UI_DATA_REQUESTS.md#claude-review--milestone-a-count-display).

**Verified here**

- TypeScript and the Vite production build passed. Impeccable returned no detector findings. `git diff --check` passed.
- A DOM harness ran the production bundle for four real exports × six targets × five groups, plus 30 legacy and missing-data fixture views. All 150 checks of headline counts, selected IDs, path and decision-strip SVG presence, replay axis and benchmark mode passed. The harness supplied element widths for Plot and did not measure layout.
- MS MARCO HNSW at 0.95 resolves All to 2,500 and example #711, Hard to 101 and #2193, and more work or lower recall to 440 and #2732. The published Budget Beam time ratio is 1.33× (95% CI 1.25–1.40).

**Corrected Milestone A layout verified.** The subsequent regular macOS Terminal pass and the All and Hard captures in `~/bb-data/app/shots/results-a/` supersede the initial visibility failure. These are historical replay-layout baselines.

```sh
cd "$HOME/Code/budget-beam"
set -o pipefail
BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 \
  APP_SHOTS_DIR="$PWD/docs/screenshots/results-a" \
  npm --prefix app/web run e2e -- -g 'Results:' 2>&1 | tee /tmp/bb-results-a-final.log
```

## Step 2 · Results query groups

Built November 19 against a copy of the uncommitted `main` working tree at `b2a88b9`. The source checkout was read-only in this Work session. The Step 2 patch applies to that exact working tree. It includes the frontend, UI tests and the two handoff documents.

Results starts on **All queries**. The group controls show a definition, the saved count where known, and the available whole-population means. Hard and More work or lower recall follow the selected graph and target. Easy and Typical retain their saved representatives. Group averages, exhaustive member IDs and proposed Easy/Typical group counts are unavailable in these exports. No membership rule or new metric is implemented in the frontend.

The next card labels the **Example query** by held-out ID. Open replay to see the existing path, method stops, decision strip and table. All queries also exposes every saved replay, the original curated overlay and the seeded random sequence. Changing graph, target or group closes the detail and resolves the new example. The published whole-benchmark comparison has a separate heading, link, target and provenance-backed population. Time and Distances continue to select the appropriate replay and benchmark sources. Group summary columns always label their counted measures.

| Files | Change |
| --- | --- |
| `app/web/src/features/QueryGroups.tsx`, `app/web/src/pages/Results.tsx` | Group selection and summaries, scoped example drill-down, benchmark heading and explicit unavailable states |
| `app/web/src/lib/data.ts`, `app/web/src/features/Info.tsx` | Read the published population from the benchmark source, including the provenance popover |
| `app/web/e2e/app.spec.ts` | Group, target, graph, replay, zero, missing-data and legacy regressions. Screenshot run adds `results_hard.png`. |
| `docs/CLAUDE_UI_DATA_REQUESTS.md` | Current export coverage, exact missing fields and verification criteria |

**Checks passed.** TypeScript and the Vite production build. A DOM harness executed the built bundle with the real exports for four graphs × six targets × five groups. It checked the default, counts, means, individual IDs, calibrated-range gating, saved replay in both modes, overlay, draws, method markers and diamond toggle. Additional fixtures checked missing timing probes, missing pool counts, count without replay and explicit zero. A read-only source trace check verified 2,500 unique half-B IDs, 101 Hard, 440 flagged and the two methods’ recall and distance values for all 39 saved MS MARCO HNSW queries at 0.95. No export or cache was regenerated.

**Browser status.** Playwright 1.48.2 defaults to installed Google Chrome. `PW_CHANNEL=chromium` selects the separate cached Chromium revision 1140. In the Step 1 log Chrome PID 93422 launched, then the corresponding macOS crash report recorded SIGABRT in application registration with VS Code responsible. The reported earlier macOS Terminal pass used installed Chrome on port 18772. This session discovered 16 Playwright tests. The Results run stopped before Chrome launch because macOS denied binding 127.0.0.1:18772 in the managed shell. The DOM checks do not validate browser layout. No fresh Step 2 screenshot was inspected.

After applying the patch, run this in macOS Terminal from the project checkout. Port 18772 must be free or serving this build with live search enabled. The Step 1 server on 18774 has live search disabled.

```sh
cd "$HOME/Code/budget-beam" && source .venv/bin/activate && export BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR="$HOME/bb-data/app/shots/step-2" && (cd app/web && npm run build && npx --no-install playwright test --max-failures=1) && open "$APP_SHOTS_DIR/results_hard.png"
```

**Next milestone.** Close the Terminal browser check and review All and Hard screenshots. Claude owns the counted membership index, paired subgroup means and approval of the proposed Easy/Typical definitions. Integrate the verified index before enabling complete member browsing and subgroup random draws. Step 3 is Live Search group → query → ranked results. The next visual pass should keep graphite and orange, refine corners and spacing consistently, and use restrained motion with reduced-motion support.

## Step 1 · Shell and navigation

Implemented November 19 on `main` in `~/Code/budget-beam` as uncommitted work. Every fresh load starts on the 64 px icon rail, including browsers with the legacy open preference. The orange diamond is the expand/collapse button, with a tooltip, visible focus and an accessible name and expanded state. Desktop route changes retain the current drawer state. Below 1100 px the drawer overlays the page. Escape, the scrim and route selection dismiss it and return focus to the diamond. The page behind the open overlay is inert.

| Files | Change |
| --- | --- |
| `app/web/src/components/AppShell.tsx` | In-memory drawer state, diamond button, named route links, narrow overlay focus and dismissal |
| `app/web/e2e/app.spec.ts` | Fresh-load and legacy-preference regressions, desktop routing and Back, keyboard and overlay interactions, both layouts at each desktop size, configurable screenshot directory |
| `app/README.md`, `docs/UI_CONTEXT.md`, `docs/UI_HANDOFF.md` | Navigation behavior, screenshot output and verification |
| `docs/UI_REDESIGN.md`, `docs/CLAUDE_UI_DATA_REQUESTS.md` | Synced both planning documents from the separate checkout. Navigation added no data request. |

The production build and 40 app/demo Python tests passed. Impeccable reported no findings and `git diff --check` passed. A DOM harness against the served production bundle checked all five direct routes with the saved open preference, both desktop drawer states through client navigation and Back, narrow Escape, scrim and route dismissal, and focus return. It also matched a displayed Results ratio to its export.

The Playwright runner discovered 14 tests and stopped at the first Chrome launch with `Error: browserType.launch: Target page, context or browser has been closed`. The full log is at `/private/tmp/budget-beam-step-1-playwright.log`. No browser assertions ran. Native keyboard activation, layout and paint, and the fresh screenshot remain pending. The existing `~/bb-data/app/shots/results.png` is the November 19 Terminal baseline. The command below saves the new screenshots under `~/bb-data/app/shots/step-1/` and opens the 1440 × 900 `results.png`.

```sh
cd "$HOME/Code/budget-beam" && source .venv/bin/activate && export BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR="$HOME/bb-data/app/shots/step-1" && (cd app/web && npx playwright test) && open "$APP_SHOTS_DIR/results.png"
```

Next, close out the Step 1 browser check, then start Step 2 in [UI_REDESIGN.md](UI_REDESIGN.md). Inspect the saved data for a complete Results membership index, record gaps in [CLAUDE_UI_DATA_REQUESTS.md](CLAUDE_UI_DATA_REQUESTS.md), and proceed with the independent Results controls and legacy replay flow using verified values.

## SSD page wording (Nov 23)

The Vamana SSD pages repeated one long storage note on every card. The note is now one short sentence (`SSD_NOTE` in `demo/wording.py`) shown once per page: at the top of Results and Live Search and on its Overview row. The replay, group chart, published benchmark, walk and ranked-results cards no longer repeat it. The no-path-timing reason, the time label and the whole-query timing line are shorter, and the group note reads "Ratios are against each record's own plain-search baseline."

I patched the old strings in place in `~/bb-data/demo` and `demo/fixtures` (text only, no numbers). Verified: `tsc`, the production build and `make test-app`. Browser check of the page is pending.

## State at the Step 1 handoff

The U1 follow-up and Step 1 navigation are implemented in `~/Code/budget-beam`. The Results replay switches between Time and Distances, the recorded comparison uses shorter labels and aligned columns, and the authors’ section appears only on the applicable HNSW graphs. Overview shows headline records, Live Search runs held-out queries, and Load Test and Lab show placeholders. All five pages default to dark mode.

[UI_CONTEXT.md](UI_CONTEXT.md) records the Claude project’s UI decisions, the roadmap, the data and display rules, and a first-session prompt for either agent.

## Implementation history

| Owner | Change |
| --- | --- |
| Claude Code, U1, `b2a88b9` | Built the five-page shell, FastAPI server, recorded Results replay and Live Search. Load Test and Lab are placeholders. |
| Claude Code, interrupted follow-up | Shared the instrumented timing code in `demo/probe.py`, exported timings per example and method, wired Results and its method table to the data, and began the recorded chart cleanup. All four local exports finished. The original checkout held these changes as uncommitted edits. |
| Codex, `ui/results-replay` | Preserved Claude’s working state as local checkpoint `634645d`. Finished chart labels, aligned status rows, corrected distance-mode captions and kept counted ratios in the row details. Empty authors’ sections are omitted. |
| Codex, verification | Corrected the time-axis lower bound for recorded and live paths. Some methods finished before the first checkpoint on the reference path. Updated the browser regressions and app documentation. |
| Codex, dark theme, local changes on `main` | Made dark the default for all routes and native controls. Shared the CSS palette with Plot and SVG swatches. Updated axes, grids, hatching, decision bars, badges, control borders, tooltips, scrollbars and the drawer scrim. Preserved the layout, interactions, and method shapes, including hollow tuned markers and the dashed oracle. |
| Codex, graphite dashboard, local changes on `main` | Refined the five pages with neutral graphite surfaces, dark selected states, inset search charts, raised menus, and quieter table headers. Warm orange highlights primary actions and the Budget Beam benchmark row. Method colors and shapes, benchmark data, and page structure follow U1. |

## What the screens mean

- Overview reads `/api/overview`. The server copies the 0.95 and 0.97 Budget Beam Pareto rows and paired `vs_rule` records. The table shows time over the fastest plain reference in the record, distances over fixed ef, and a paired ratio over the cheapest other default rule. It has no mode switch. The 0.95 MS MARCO HNSW headline is 1.33× (95% CI 1.25–1.40). The separately timed pair against the tuned cap-128 one-shot is a tie (1.01×, 0.98–1.05).
- Results reads `/data/<exp>.json`, built by `demo/export.py`. In Distances mode the reference line decodes the plain search’s per-list-size work and recall. In Time mode the reference line uses the plain staged path’s saved checkpoint times. Each marker uses its own method’s stopping cost and recall. The table uses saved instrumented totals and percentiles in Time mode, from 30 warm-cache runs. The decision strip places the same predicted gain per distance and price on the chosen horizontal axis. Losses use more distances or lower recall against matched fixed ef as the criterion in either mode. All overlays only the available curated picks.
- The adjacent benchmark chart uses committed quiet-run records for 2,500 held-out queries at exact mean recall. `demo/recorded.py` copies `pareto`, the `tuned` rows and their provenance, and the `baselines` block. Check the time denominator in each record. Some tuned timing runs used fixed ef as their only plain reference. Counted-only tuned ratios in row details use Budget Beam as the denominator and answer a different question from speedup over plain search. The aggregate oracle is a counted bound.
- Distances come from counted work. A legacy export without a timing probe displays the counted path and labels the fallback. Its aggregate timing results remain available.
- The authors’ comparisons apply to MS MARCO HNSW and GIST1M HNSW. Their ratios use their own plain HNSW baseline. NSG and Vamana omit this section. Refused and out-of-range measurements stay labeled on applicable graphs.
- Live Search gets choices from the export and measurements from `/api/query`. `demo/live.py` checks the live trace and stops against replay and, for stored examples, against the export. In Time mode `demo/probe.py` supplies the path and marker timings from 30 warm-cache instrumented runs. The table uses the separate timed loop, 100 runs by default. Distances mode shows live counts checked against replay. A mismatch returns an error.
- The local data and exports are in `~/bb-data`. The dark palette lives in `app/web/src/index.css`. Tailwind, `COLORS` in `app/web/src/lib/data.ts`, and Plot’s shared style read those tokens.

## Run on Sammarth’s Mac

From the checkout containing this file, with the installed dependencies and core:

```sh
export BUDGET_BEAM_DATA="$HOME/bb-data"
(cd app/web && npm run build)
PYTHONPATH=python .venv/bin/python -m app.server
```

Open [Results](http://127.0.0.1:8770/results). Stop the server with Ctrl+C. For recorded Results alone, add `--no-live` to the server command. Subshells keep the terminal in the repository root.

## Earlier verification and transfer

The Claude project has the app plan, handoff, resolved blueprint, and test plan. The resolved blueprint governs research claims. [CS 839 project](https://claude.ai/cowork/project/01a10ef5-3564-74aa-9dbb-9a509cdb79d0)

- The previous session reported **560 passed, 1 skipped** across the core, demo and app. It rendered Results for all four exports, six targets and both modes, and checked all 8,778 saved method timings against the chart bounds.
- Onboarding and dark theme on `main`: checked the worktree and diff, traced the three implemented data paths and checked committed Pareto, paired, tuned, oracle and authors’ records. All four local exports have timing probes. `make build`, the TypeScript and Vite production build, and 40 app/demo Python tests passed. Local FastAPI served the build, Overview and exports. A real MS MARCO HNSW query returned `matches_export: true` with both live timing sources.
- Against the running server, a DOM harness rendered all five routes and exercised Results in both modes with synthetic chart widths for 1280×720, 1440×900 and 1920×1080. It checked the SVG theme token references, plotted data, the table, Loss and All, both HNSW authors’ blocks, NSG/Vamana omission, the legacy fallback and both Live Search modes. Palette checks gave 8.24:1 for muted text on cards, 6.63:1 on hover surfaces, and 6.65:1 or higher for the method colors on cards. The Impeccable detector reported no findings on changed files.
- The Playwright suite found 12 tests. All stopped at Chrome launch, before page assertions. Headless Shell reported a macOS Mach rendezvous permission denial. Bundled Chromium, Firefox and WebKit also exited before navigation, and computer use was not approved for Chrome. Localhost itself worked. Browser layout, paint and screenshots at the requested sizes remain pending. Existing screenshots predate the theme.
- Graphite dashboard refinement: the production build passed. The DOM harness checked all five routes and both Results modes at synthetic widths for 1280×720, 1440×900, and 1920×1080, including selected control states and the inset plot. Live Search answered in both modes. Secondary text measured at least 6.08:1 across the surfaces checked, and the selected-control outline measured 3.11:1. A targeted Playwright rerun stopped at browser launch again, so browser layout and paint remain pending.
- Development checkout for the U1 follow-up: `~/Documents/Codex/2026-11-19/new-chat/budget-beam`, branch `ui/results-replay`. The original `~/Code/budget-beam` checkout contains Claude’s portion and the completed follow-up patch. Verified the applied patch with a reverse check. The separate UI-context update includes this handoff refresh and the repository entry points.
