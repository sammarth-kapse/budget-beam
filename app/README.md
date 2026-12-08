# Budget Beam app (task U1)

The demo grown into an app: a left navigation drawer and four pages. It replaces the one
screen of `demo/web` and `demo/serve.py`; the export, the live search and their checks
stay in `demo/` (`export.py`, `live.py`, ...), imported by the server.

| Page | What it shows | Where the numbers come from |
| --- | --- | --- |
| Overview | What Budget Beam is, headline time speedups and paired ratios over the best other rule at 0.95 and 0.97, and Budget Beam's time speedup across recall targets on the three in-RAM MS MARCO graphs (HNSW, NSG and Vamana). The SSD experiment is on Results and Live search, not Overview | copied from `results/<exp>/pareto/` by the server (`app/server/overview.py`) |
| Results | Two charts. The method comparison at exactly the target uses the published records for All and group records for other groups. "Methods across recall targets" shows the published rows across targets. | the export's published comparison and group records |
| Live search | A test query or supported typed text, with ranked results, a paired search walk, path chart, decision strip and method table | the server's live answer only (`demo/live.py`), labelled "live, this laptop" |
| Load test | MS MARCO and GIST1M capacity, timetable latency and N-user latency from the default stored run. The recorded timetable has its own section and load control. | B1/B2 read-only endpoints under `/api/loadtest`. Both sections work with `--no-live`. |

## Commands

Run from the repository root with the existing `.venv`.

```
export BUDGET_BEAM_DATA=/path/to/data      # the folder with the experiment caches and demo/<exp>.json
# install (needs the network once; the app never does)
./.venv/bin/python -m pip install -r app/requirements.txt
(cd app/web && npm ci)
# build: the core (for the live search's checkpoint clocks) and the web app
make build
(cd app/web && npm run build)
# the exports, if missing or stale (run outside a quiet benchmark)
PYTHONPATH=python ./.venv/bin/python -m demo.export --exp msmarco1m      # also msmarco1m_nsg, msmarco1m_vamana, gist1m
# run on http://127.0.0.1:8770 (loads msmarco1m and msmarco1m_nsg's live engines at start and keeps
# them; --load names others, comma-separated, '' for none; --no-live for the build, the exports
# and the records only; --port to move it)
./.venv/bin/python -m app.server
# test the server and live search using synthetic data
./.venv/bin/python -m pytest app/tests demo/tests -q
# develop: Vite on :5173, proxying /api and /data to the server on :8770
(cd app/web && npm run dev)
```

VS Code’s **Budget Beam backend** launch configuration and both Budget Beam
tasks use the checkout’s interpreter explicitly. For backend startup, VS Code
needs the repo’s `data` directory or `BUDGET_BEAM_DATA` in its environment.
If VS Code already remembers another interpreter for this workspace, use
**Python: Select Interpreter** once and select `.venv/bin/python` for editor
features and Test Explorer.

Verify the interpreter from the repository root.

```sh
./.venv/bin/python -X faulthandler -c 'import sys; print(sys.executable, sys.prefix, sys.base_prefix, sep=chr(10))'
```

On Sammarth’s Mac, `sys.executable` should be
`/Users/sammarth/Code/budget-beam/.venv/bin/python` and `sys.prefix` the checkout’s
`.venv`. A different `sys.base_prefix` identifies the base Python installation.
The Homebrew framework can appear in a crash report from a virtual-environment process.

## Browser tests on macOS

On the affected VS Code/Codex setup, macOS aborts browser and Qt GUI processes in
HIServices `_RegisterApplication` with `SIGABRT`. Headless launches can hit the
same restriction. For Codex, request approval to run the browser command
outside its sandbox. When the session uses `approval_policy = "never"` or the
client cannot grant escalation, run it in regular macOS Terminal. The Step 2
suite passed there with installed Chrome and port 18772. Keep Chromium’s own
sandbox enabled. [Codex GUI registration issue](https://github.com/openai/codex/issues/30043)

The Playwright config stops before launching a browser when Codex marks the
macOS process as sandboxed with `CODEX_SANDBOX=seatbelt`. Test discovery
with `--list` still works there.

```sh
cd /Users/sammarth/Code/budget-beam
export BUDGET_BEAM_DATA="$HOME/bb-data" APP_PORT=18772 PW_CHANNEL=chrome
# One browser smoke test
npm --prefix app/web run e2e -- -g 'Results: exports without checkpoint times'
# Full suite
npm --prefix app/web run e2e
```

The entry point builds the frontend and uses the repository’s Playwright
installation. Use a free port or the running Budget Beam backend started with
`.venv/bin/python`. For the full suite, leave live search enabled. For
Playwright-managed Chromium, install it with `(cd app/web && npx --no-install playwright install chromium)`
and set `PW_CHANNEL=chromium`.

Playwright serves Results and Overview tests with `--no-live` on `APP_PORT + 1`. The remaining tests use the live-capable server on `APP_PORT` (default 8770). The suite reads the real exports, records and caches, checks every page
at 1280 x 720, 1440 x 900 and 1920 x 1080 with the drawer open and closed (no overlapping
boxes, no sideways page scroll), and saves screenshots at 1440 x 900 to
`$BUDGET_BEAM_DATA/app/shots/` (`overview.png`, `results.png`, `results_full.png`, `results_hard.png`, `results_out_of_range.png`,
`live.png`, `live_full.png`, `load-test.png`). Set `APP_SHOTS_DIR` to keep
a run's screenshots in a separate directory. The live server loads msmarco1m and msmarco1m_nsg's
engines at start; any other graph takes the one extra slot (a few minutes in all). Use an
`APP_PORT` no other server holds: the suite reuses a server already on its ports.

## Server (`app/server`)

FastAPI under uvicorn, bound to 127.0.0.1 only; no docs pages (they load scripts from a
CDN), no network at run time, and it writes nothing (no records, caches or exports; a test
checks `results/` and the data folder are untouched). Two live engines stay resident,
msmarco1m and msmarco1m_nsg (`--load`, default "msmarco1m,msmarco1m_nsg"); any other
experiment takes the one extra slot, replacing its last occupant. Engines load read-only in
the background, one at a time, and a search waits while a load runs (the page says "waiting
for <graph> to finish loading"); the server prints its resident memory once both are loaded.

- `GET /api/health`, `GET /api/overview`, `GET /data/index.json`, `GET /data/<exp>.json`
- `GET /api/experiments` (the engine state: `ready`, `loading`, `loaded`, `resident`, and each ready engine's half-B indices)
- `GET /data/groups/<exp>.json` supplies membership, representatives, query text and per-method `at_target` records.
- `GET /data/curated/<exp>.json` supplies the ordered Live Search sample lists by target and category.
- `GET /data/replays/<exp>/<test_index>.json` serves one saved path, decisions and warm-cache timings (no page draws it since UI-3b; kept for the export's checks and tools). A 404 falls back to the same ID in the export.
- Opening Search walk requests one shared projection from `/api/walk` for the selected pair. Test queries use GET and submitted custom text uses POST.
- `POST /api/search` accepts experiment, target and custom text when the loaded engine advertises the capability.
- `POST /api/load {"experiment": ...}`: an unknown experiment is refused (400)
- `GET /api/query?exp=&target=&query=`: 409 while loading, 422 with the reason when the live
  search and the replay disagree (never a number), 400 for a query that is not half B
- anything else serves the web app (its pages are client-side routes)

## Times on the Live search page

Every time quoted in words, in the note above the path and at each method stop, is the timed
pass's median (`TimedSearch.run_pass`, 100 runs per method, rotated order), labelled
"timed, N runs, this laptop": the same number as the table. The path chart's x axis in Time
mode is cumulative time at each checkpoint from a separate instrumented pass:
`TimedSearch.run_instrumented_stages` (`cpp/src/timed_search_stages.cpp`) runs
`run_query_probed_stages` (`cpp/src/probed_query.cpp`), which reads a clock at the end of each
checkpoint. The path is the plain staged search over the whole grid; its work at every
checkpoint must equal the cached trace's. Each method's marker sits at its own instrumented
run's total (medians of 30 runs in rotated order), and every run must stop where the checked
live search did, or the server refuses. A marker is drawn only where its total is not below
the path's own clock at that method's stop and at most 1.25 times it (for a stop between two
checkpoints, the clocks of the two around it); otherwise it is left out, no number is
adjusted, and one line says the path and totals were timed separately and disagree. Only the
live run is drawn: the saved replay was removed from Live in UI-3b. `run_query_probed`, used by
the `timed` and `overhead` steps, is the same template with the checkpoint clocks compiled out.

## Web app (`app/web`)

React + TypeScript + Vite, Tailwind CSS, shadcn/ui-style components on Radix (select,
segmented control, popover, tooltip), lucide icons, charts with Observable Plot (no
hand-drawn SVG charts; the small method swatches in tables are icons). IBM Plex Sans and
Mono bundled into the build. Three text sizes (13, 15 and 22 px), tabular figures, numbers
right-aligned in their own columns. All four pages use a dark graphite theme with inset chart
backgrounds and dark selected controls. Shared CSS tokens style the controls, tables and Plot
marks. Budget Beam and primary actions use warm orange, fixed ef uses blue,
the one-shot family uses green (tuned variants are hollow), recall target uses pink,
patience uses slate, the oracle uses a light dashed mark, and the authors' rows use cyan squares.
Every fresh page load starts with a 64 px icon rail. The orange beam logo (a search beam
ending at a stop bar) toggles a 232 px drawer with labels. Below 1100 px the drawer opens over
the page. The logo is chosen in `app/web/src/lib/logo.ts`: `LOGO_NAME` picks one of `LOGOS`
(`beamStop`, the default; `steppedBeam` and `nodeFan` are the other candidates); the favicon
(`app/web/index.html`), the method swatches and Budget Beam's chart marker use the simplified
beam mark (`BEAM`, `beamPath`, `beamD` in the same file).

Results opens on MS MARCO 1M · NSG at target 0.95 and Live search on MS MARCO 1M · HNSW at 0.97, on
every load and reload (`PAGE_DEFAULTS` in `app/web/src/lib/data.ts`). Each of the two pages then
keeps its own graph and target while the app stays open; Time / Distances is shared.

Results opens on All queries and has two charts with a divider between them. The method
comparison at exactly the target lists Budget Beam first and ranks the other rows by value.
All gives each record's verdict. Outcome groups compare at their achieved recalls and give
the time or distance ratio with the cost and recall in words, such as "slower · higher recall".
Verdicts apply only to All. Every group has one plain line saying which queries it holds; under
the chart of Hard, Later stop, More work or lower recall and Typical savings one shared line says
"Groups are chosen by outcome; ratios describe these queries, not a kind of query."


"Methods across recall targets" shows each method's own recorded ratio against plain search
in that row's run. Time / Distances selects the measure, and a thin vertical line marks the
selected target. Budget Beam is always shown. The best tuned one-shot variant and the
fixed-ef 1× line are shown by default, and reload restores those defaults. The chart labels
gaps such as out of range, not timed and no record. Hollow markers without a bar show values
with no interval.

On Results, A, T, H, S (Later stop), L and E select groups and I opens the group and sampling guide. On both Results and Live Search, 1 to 6 select targets, M switches the measurement mode and G selects the next graph.

Live Search opens empty. Choosing Hard selects "how big is a nether portal?" and Easy selects
"define pragmatic idealism", each pinned at the top of its list wherever the groups file counts
it as a member of that group at that graph and target, ahead of the curated samples (kept whole,
in order, without a duplicate); otherwise the curated list shows unchanged and nothing is selected. Choose a sample, enter a test query ID, or type supported custom text, then press Search or Enter. The optional difficulty filter selects the curated sample list. When the curated file is missing, the list shows the current category's members. Random sample draws from the full membership of the selected category for the active graph and target. No filter uses the All group. A draw outside the curated list appears as a temporary option. Random sample fills the draft for Search to submit.

After a search, changing the target reruns the same submitted query. The result cards stay open, keep their method choices and scroll position, and show "Updating · showing <old target>" until the new answer arrives. Answers for a target that is no longer active are never shown. An edited or unsent draft is not searched until Search is pressed. A successful test-query search sets Difficulty from the query's membership at that graph and target: the current category if the query belongs to it, otherwise the first one in display order that holds it, otherwise No filter. Typed text uses No filter.

The note above the Live search path gives the time difference from the timed pass (labelled "timed, N runs, this laptop"), the distance difference and both recalls; its info note says the path is placed by a separate instrumented pass and live timings vary with machine load.

The group comparison lists every method at every target. A tuned rule with no timed row, or no rule, follows the numeric rows with its plain reason on the row ("Not timed (rule on the at32 grid)", "Unavailable · no rule chosen at this target"). The tuning notes of the best tuned one-shot and the one-shot at its per-target cap quote the same-night pair with Budget Beam from the groups file (`groups.all.at_target[method].pair_vs_budget_beam`), from Budget Beam's side in the active Time / Distances mode, or the reason there is none.

Ranked results and Search walk start collapsed. The walk opens at step 0: the entry point only,
nothing searched and no results; step 1 is the first expansion. Each plot shows the current list
size L, large and faint in its bottom-right corner, behind the nodes and edges. Use the slider or Previous and Next to step through provisional rankings and see each method stop. Hollow rings mark provisional results and triangles mark returned true neighbours at each method's stop. The path chart and method table follow.

## Honesty rules (as in `demo/README.md`)

- Records are copied, never computed: every recorded value carries its path and commits.
- Live is labelled live, and live numbers never appear on Results or Overview.
- One decision code path: stops come from the C++ policies; the live search must agree with the export's replay of the same query.
- Half-A knobs, half-B queries; picks by stored rule; losses drawn as losses; out-of-range
  and untimed rows kept and labelled.
- Never run the live search during a quiet run: loading uses every core and the live
  search times queries.
