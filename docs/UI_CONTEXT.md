# Budget Beam UI context

This is the repository guide for UI work by Codex or Claude Code. It captures the UI decisions from the Claude CS 839 project and the implementation details verified in the repository. Use [UI_HANDOFF.md](UI_HANDOFF.md) for the latest changes, tests, and pending work. Update this guide when a UI decision changes.

## Which sources to use

- Claude’s `budget-beam-app-plan.md` of November 19 defines the five-page app and the U1–U7 roadmap. It supersedes the earlier single-screen layout and the D3 restriction on the replay’s time axis.
- Claude’s earlier `budget-beam-ui-plan.md` and `budget-beam-ui-redesign.md` explain the demo narrative, encoding, visible controls, provenance, and choice of a dot-and-interval comparison. Use their guidance where the current app plan agrees.
- Claude’s `budget-beam-blueprint-resolved.md` governs the talk wording and research claims. Its `budget-beam-handoff.md` and `budget-beam-test-plan.md` provide the experiment history. Use the committed records in `results/` for values, intervals, and availability.
- The running code and tests establish what is implemented. The worktree can have pending user changes on top of the last commit. Check `git status` and `git diff` before changing code.

The [Claude project](https://claude.ai/cowork/project/01a10ef5-3564-74aa-9dbb-9a509cdb79d0) contains the original documents. The repository guide and handoff carry the UI context into terminal sessions.

## What Budget Beam should communicate

Budget Beam allocates search work across queries for a *mean* recall target. Fixed ef uses a common search effort. Budget Beam evaluates a shared price at checkpoints and stops when the predicted recall gain per extra unit of work falls below it. Easy queries can stop earlier, while some hard queries benefit from searching past fixed ef.

For the demo, start on Results at MS MARCO HNSW and target 0.95. Compare the replay of #711 in All with #2193 in Hard. Read Hard’s time ratio alongside both achieved recalls. Read the equal-recall time claim from the separate published benchmark. On Live Search, choose Hard and sample #2193 (“define seasickness”). Compare the ranked neighbors, then show its path and stopping decisions. Narrate counted distances. Single-query timings come from this laptop with warm caches.

The resolved talk blueprint cites 1.33× the search speed of the fastest plain search at 0.95 on MS MARCO HNSW, with a tie in time against the one-shot tuned per target. At 0.95, Budget Beam still uses 5–9% fewer distances than stronger tuned one-shot rivals in the cited MS MARCO comparisons. Extra cost per distance explains how these results can coexist. Read the specific record before expanding those statements to another graph, target, or rival.

## Current pages and roadmap

| Page | Implemented | Planned |
| --- | --- | --- |
| Overview, `/` | Method summary, headline 0.95 and 0.97 comparisons, links | Explain the idea in one picture and make the basis of the headline easy to see |
| Results, `/results` | Any group member’s replay, the group’s at-target ratios with paired recalls, and the published whole-benchmark comparison. Legacy exports retain saved replays. | The larger U2 record explorer remains in the backlog. |
| Live Search, `/live` | Direct ID or supported MS MARCO text search, optional difficulty filter and sample, ranked neighbors by method, exact vector reference, path and timings. GIST uses descriptor IDs. | Step 5 will use the groups file’s query text. |
| Search trace | No graph-walk view in U1 | **U4**, optional after U3. Compare the visited parts of two methods’ graphs with visit order and stopping point. Label a 2D projection as a projection. The plan considered graphology and sigma.js for this view. |
| Load Test, `/load-test` | Placeholder | **U5** shows recorded open-loop latency against offered load, including queue wait. A small live run is optional and would be labeled as a laptop measurement. |
| Lab, `/lab` | Placeholder | **U6** covers upload (`.fvecs` or `.npy`), compatible index choices, build, ground truth, train, and handoff to Live Search. The proposed local SQLite store is for data sets, indexes and jobs in `$BUDGET_BEAM_DATA/app/`. Lab is outside the talk demo. |

U7 covers presentation polish, a video of the demo path, and documentation. Claude’s November 19 plan put U2 and U3 ahead of the November 25 talk freeze. The report’s publication figures are a separate deliverable. **U1 is implemented.** Follow-up fixes and browser verification are tracked in the handoff.

## Data and labeling

- The four supported experiments are MS MARCO 1M HNSW (`msmarco1m`), NSG (`msmarco1m_nsg`), Vamana (`msmarco1m_vamana`), and GIST1M HNSW (`gist1m`). The target controls offer 0.90, 0.92, 0.95, 0.97, 0.98, and 0.99. Show unavailable measures explicitly.
- Calibrate on calibration queries and report on the 2,500 test queries (not used to train the model or choose its settings). All uses that entire population. The group export supplies the eligible members, achieved recalls and work. MS MARCO has full replay stores. GIST1M currently has saved export examples.
- The query chart uses counted distances or its saved probe on this laptop, warm cache. The group and published charts show ratios from quiet-machine records. Legacy replay timings are saved instrumented measurements. Live path timings come from instrumented checkpoints and the live method table uses a separate timed loop.
- Preserve exact target mean recall and the relevant denominator. Our time speedups use the fastest plain search in the record. Counted-distance ratios use fixed ef. Pairwise comparisons against a tuned rival keep their own baseline, interval and verdict. Distinguish no record, out of range, counted only, and refused. Preserve ties and losses.
- The paper authors’ DARTH, DARTH+, and LAET comparisons use their own plain HNSW denominator. Show that block for MS MARCO HNSW and GIST1M HNSW where records exist. NSG and Vamana omit the block. Keep the authors’ runs visibly distinct from our implementations. Show commit and record details through the info control on Results.
- Copy aggregate measurements from committed records with their provenance. Existing code reads `pareto/`, `tuned/`, and `baselines/`. For U2 investigate sibling k and corpus-size experiments and records under `holdout/`, `overhead/`, and `ablate/`. Confirm availability by graph, target and measure before designing selectors or charts. Keep benchmark data and caches read-only when developing the app.

## Interface and implementation

- The five pages share a left navigation rail that starts collapsed on every fresh load. The orange diamond expands or collapses it. Desktop route changes keep its current state. On narrow screens, Escape, the scrim and route selection dismiss the overlay and return focus to the diamond. Results uses A/T/H/S/L/E for groups and I for provenance. Live Search uses native query and sample controls. Both use 1–6 for targets, M for Time / Distances, and G for graph.
- Keep the minimal, projector-readable design. Use aligned, tabular numbers, clear chart and table headings, independent table scrolling on smaller windows, and visible loss and unavailable statuses. All five pages default to dark mode. The shared graphite palette uses a dark canvas, slightly raised cards, inset chart backgrounds and elevated menus. Selected controls use a lighter dark fill and an inset outline. Warm orange marks Budget Beam and primary actions. Fixed ef stays blue, one-shot green, recall target pink, patience slate, and the authors’ rows cyan. Keep hollow markers for tuned variants and the dashed oracle marker. Use the shared CSS tokens for both HTML and charts.
- React, TypeScript, Vite, Tailwind, Radix components styled in the shadcn style, Lucide, and Observable Plot are already in place. Reuse the UI components for controls and Plot for standard charts. Paths and stop markers visualize values from the export or engine, with stops computed only in the existing C++ policy code.
- `app/web/src/pages/` owns the pages. Start at `App.tsx`, `components/AppShell.tsx`, and `lib/store.tsx` for routes and shared state. `lib/data.ts` and `lib/types.ts` describe data and labels. `features/` and `charts/` hold tables, controls, and plots.
- FastAPI under `app/server/` serves the build on loopback, exposes saved exports and overview data, and loads one live engine at a time. `demo/export.py`, `demo/recorded.py`, `demo/probe.py`, and `demo/live.py` bridge the experiment records, local caches, and C++ core. The default data directory on Sammarth’s Mac is `~/bb-data` when set via `BUDGET_BEAM_DATA`.
- Group comparisons rank available `groups[g].at_target[method][mode].ratio` values from highest to lowest before rounding. Exact ties keep target method order. Methods without an estimate have individual details below the plot, with out-of-range methods last. An eligible matched replay reference appears in the footer. Each record names its own fixed-ef reference and source. The published benchmark always reads `targets[t].recorded`.

## First session prompt

Paste this into Codex or Claude Code from the repository root:

> Onboard to the Budget Beam UI. Read `AGENTS.md`, `docs/UI_CONTEXT.md`, `docs/UI_HANDOFF.md`, `app/README.md`, and `demo/README.md` end to end. Read the UI-relevant sections of `CLAUDE.md`, `docs/SCOPE.md`, `docs/DESIGN.md`, `docs/EVAL.md`, and `docs/BASELINES.md`. The UI context file carries the relevant decisions from the Claude project’s app plan, demo plan, redesign, and resolved talk blueprint. Check `git status` and `git diff`, then trace Overview, Results, and Live Search through `app/web/src`, `app/server`, `demo/export.py`, `demo/recorded.py`, `demo/probe.py`, `demo/live.py`, and the existing Playwright tests. Inspect a representative committed result for each data source you describe. Tell me briefly what is built, what is pending, and which UI constraints matter for the next change. If localhost works, build the app, run Playwright and review Results in both modes at 1280×720, 1440×900 and 1920×1080. Record any verification in `docs/UI_HANDOFF.md`. Keep this first session to onboarding and verification. Wait for my specific UI task before making feature changes.

For later tasks, name the page and the change you want. The repo instructions tell both agents to start here and log their work in the handoff.
