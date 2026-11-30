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

For the demo, start on Results at MS MARCO HNSW and target 0.95. Read the equal-recall time claim from the published comparison in All, then Hard’s time ratio alongside both achieved recalls (outcome groups give no verdict). Below, the saving chart shows how that claim changes with the recall target, and "Methods across recall targets" shows every method’s own record at each target. On Live Search, choose Hard and sample #2193 (“define seasickness”), then press Search. Compare the ranked neighbours, then open Search walk and scrub past the fixed ef stop. Narrate counted distances. Single-query timings come from this laptop with warm caches.

The resolved talk blueprint cites 1.33× the search speed of the fastest plain search at 0.95 on MS MARCO HNSW, with a tie in time against the one-shot tuned per target. At 0.95, Budget Beam still uses 5–9% fewer distances than stronger tuned one-shot rivals in the cited MS MARCO comparisons. Extra cost per distance explains how these results can coexist. Read the specific record before expanding those statements to another graph, target, or rival.

## Current pages and roadmap

| Page | Implemented | Planned |
| --- | --- | --- |
| Overview, `/` | Method summary, headline 0.95 and 0.97 comparisons, Budget Beam’s time speedup at every recall target by MS MARCO graph, the SSD experiment’s table, links | Explain the idea in one picture and make the basis of the headline easy to see |
| Results, `/results` | Three charts, no replay (since UI-3): the method comparison at exactly the target (All: published records with verdicts; other groups: their records with paired recalls and the cost and recall in words, no verdict), the saving by recall target in the measure Time / Distances selects, and every method across the recall targets. | The larger U2 record explorer remains in the backlog. |
| Live Search, `/live` | Direct ID or supported MS MARCO text search, curated samples and Random by difficulty, ranked neighbors by method, exact vector reference, the live path only (no saved run since UI-3b) and timings. GIST uses descriptor IDs. | Presentation review. |
| Search walk | Paired Canvas plots share one on-demand projection and expansion slider. Both methods open at their final state and show their own checkpoint rankings as the slider moves. | Presentation review. |
| Load Test, `/load-test` | Default stored HNSW run by dataset, capacity and measured recall, timetable and N-user latency, and a separate recorded timetable. See B2 for source and comparability rules. | Presentation review. |

U7 covers presentation polish, a video of the demo path, and documentation. Claude’s November 19 plan put U2 and U3 ahead of the November 25 talk freeze. The report’s publication figures are a separate deliverable. **U1 is implemented.** Follow-up fixes and browser verification are tracked in the handoff.

## Data and labeling

- The four supported experiments are MS MARCO 1M HNSW (`msmarco1m`), NSG (`msmarco1m_nsg`), Vamana (`msmarco1m_vamana`), and GIST1M HNSW (`gist1m`). The target controls offer 0.90, 0.92, 0.95, 0.97, 0.98, and 0.99. Show unavailable measures explicitly.
- Calibrate on calibration queries and report on the 2,500 test queries. All uses that entire population. The group export supplies the eligible members, achieved recalls and work. The replay stores remain on disk and behind `/data/replays/`, but no page draws a replay.
- The group and published charts show ratios from quiet-machine records; the two target charts copy each method’s recorded row at every target (ratios only, never absolute ms across quiet runs). On Live, every time in words (band note, method stops, table) is the timed loop’s median, labelled "timed, N runs, this laptop"; the path’s x positions come from the separate instrumented pass, and a marker whose total disagrees with the path’s own clock at its stop (below it, or above 1.25 times it) is not drawn.
- Preserve exact target mean recall and the relevant denominator. Our time speedups use the fastest plain search in the record. Counted-distance ratios use fixed ef. Pairwise comparisons against a tuned rival keep their own baseline, interval and verdict. Distinguish no record, out of range, counted only, and refused. Preserve ties and losses.
- The paper authors’ DARTH, DARTH+, and LAET comparisons use their own plain HNSW denominator. Show that block for MS MARCO HNSW and GIST1M HNSW where records exist. NSG and Vamana omit the block. Keep the authors’ runs visibly distinct from our implementations. Show commit and record details through the info control on Results.
- Copy aggregate measurements from committed records with their provenance. Existing code reads `pareto/`, `tuned/`, and `baselines/`. For U2 investigate sibling k and corpus-size experiments and records under `holdout/`, `overhead/`, and `ablate/`. Confirm availability by graph, target and measure before designing selectors or charts. Keep benchmark data and caches read-only when developing the app.

## Interface and implementation

- The four pages share a left navigation rail that starts collapsed on every fresh load. The orange beam logo (a search beam ending at a stop bar; `LOGO_NAME` in `app/web/src/lib/logo.ts` switches between the candidates) expands or collapses it. Desktop route changes keep its current state. On narrow screens, Escape, the scrim and route selection dismiss the overlay and return focus to the logo. Results uses A/T/H/S/L/E for groups and I for the group and sampling guide. Live Search uses native query and sample controls. Both use 1–6 for targets, M for Time / Distances, and G for graph.
- Keep the minimal, projector-readable design. Use aligned, tabular numbers, clear chart and table headings, independent table scrolling on smaller windows, and visible loss and unavailable statuses. All four pages default to dark mode. The shared graphite palette uses a dark canvas, slightly raised cards, inset chart backgrounds and elevated menus. Selected controls use a lighter dark fill and an inset outline. Warm orange marks Budget Beam and primary actions. Fixed ef stays blue, one-shot green, recall target pink, patience slate, and the authors’ rows cyan. Keep hollow markers for tuned variants and the dashed oracle marker. Use the shared CSS tokens for both HTML and charts.
- React, TypeScript, Vite, Tailwind, Radix components styled in the shadcn style, Lucide, and Observable Plot are already in place. Reuse the UI components for controls and Plot for standard charts. Paths and stop markers visualize values from the export or engine, with stops computed only in the existing C++ policy code.
- `app/web/src/pages/` owns the pages. Start at `App.tsx`, `components/AppShell.tsx`, and `lib/store.tsx` for routes and shared state. `lib/data.ts` and `lib/types.ts` describe data and labels. `features/` and `charts/` hold tables, controls, and plots.
- FastAPI under `app/server/` serves the build on loopback, exposes saved exports and overview data, and keeps two live engines resident (MS MARCO HNSW and NSG) plus one extra slot for any other graph; a search waits while an engine loads. `demo/export.py`, `demo/recorded.py`, `demo/probe.py`, and `demo/live.py` bridge the experiment records, local caches, and C++ core. The default data directory on Sammarth’s Mac is `~/bb-data` when set via `BUDGET_BEAM_DATA`.
- Comparisons put Budget Beam first, then rank the other available ratios from highest to lowest before rounding. Exact ties keep target method order. The dot-and-interval tracks share one domain covering every value and interval end, so no mark leaves its track. Methods without an estimate have inline reasons below the plot, with out-of-range methods last. An eligible matched replay reference appears in the footer. Each record names its own fixed-ef reference and source. The published benchmark always reads `targets[t].recorded`.

## First session prompt

Paste this into Codex or Claude Code from the repository root:

> Onboard to the Budget Beam UI. Read `AGENTS.md`, `docs/UI_CONTEXT.md`, `docs/UI_HANDOFF.md`, `app/README.md`, and `demo/README.md` end to end. Read the UI-relevant sections of `CLAUDE.md`, `docs/SCOPE.md`, `docs/DESIGN.md`, `docs/EVAL.md`, and `docs/BASELINES.md`. The UI context file carries the relevant decisions from the Claude project’s app plan, demo plan, redesign, and resolved talk blueprint. Check `git status` and `git diff`, then trace Overview, Results, and Live Search through `app/web/src`, `app/server`, `demo/export.py`, `demo/recorded.py`, `demo/probe.py`, `demo/live.py`, and the existing Playwright tests. Inspect a representative committed result for each data source you describe. Tell me briefly what is built, what is pending, and which UI constraints matter for the next change. If localhost works, build the app, run Playwright and review Results in both modes at 1280×720, 1440×900 and 1920×1080. Record any verification in `docs/UI_HANDOFF.md`. Keep this first session to onboarding and verification. Wait for my specific UI task before making feature changes.

For later tasks, name the page and the change you want. The repo instructions tell both agents to start here and log their work in the handoff.
