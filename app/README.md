# Budget Beam app (task U1)

The demo grown into an app: a left navigation drawer and four pages. It replaces the one
screen of `demo/web` and `demo/serve.py`; the export, the live search and their checks
stay in `demo/` (`export.py`, `live.py`, ...), imported by the server.

| Page | What it shows | Where the numbers come from |
| --- | --- | --- |
| Overview | What Budget Beam is; headline time speedups at 0.95 and 0.97 on every graph with the paired ratio over the best other rule | copied from `results/<exp>/pareto/` by the server (`app/server/overview.py`) |
| Results | A selected test query’s replay and a group comparison at exactly the target. The published benchmark follows below | replay files, group records and the export’s published comparison |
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
# the exports, if missing or stale (includes warm-cache checkpoint timings for the replay examples; run outside a quiet benchmark)
PYTHONPATH=python ./.venv/bin/python -m demo.export --exp msmarco1m      # also msmarco1m_nsg, msmarco1m_vamana, gist1m
# run on http://127.0.0.1:8770 (loads msmarco1m's live engine at start; --load '' for none,
# --no-live for the build, the exports and the records only; --port to move it)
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
a run's screenshots in a separate directory. The suite loads msmarco1m and msmarco1m_nsg's
live engines in turn (a few minutes in all).

## Server (`app/server`)

FastAPI under uvicorn, bound to 127.0.0.1 only; no docs pages (they load scripts from a
CDN), no network at run time, and it writes nothing (no records, caches or exports; a test
checks `results/` and the data folder are untouched). One experiment's live engine is held
at a time, loaded read-only in the background; the app shows the progress.

- `GET /api/health`, `GET /api/overview`, `GET /data/index.json`, `GET /data/<exp>.json`
- `GET /api/experiments` (the engine state; with an experiment loaded its half-B indices)
- `GET /data/groups/<exp>.json` supplies membership, representatives, query text and per-method `at_target` records.
- `GET /data/curated/<exp>.json` supplies the ordered Live Search sample lists by target and category.
- `GET /data/replays/<exp>/<test_index>.json` serves one saved path, decisions and warm-cache timings. A 404 falls back to the same ID in the export.
- Opening Search walk requests one shared projection from `/api/walk` for the selected pair. Test queries use GET and submitted custom text uses POST.
- `POST /api/search` accepts experiment, target and custom text when the loaded engine advertises the capability.
- `POST /api/load {"experiment": ...}`: an unknown experiment is refused (400)
- `GET /api/query?exp=&target=&query=`: 409 while loading, 422 with the reason when the live
  search and the replay disagree (never a number), 400 for a query that is not half B
- anything else serves the web app (its pages are client-side routes)

## The time axis on the Live search page

In Time mode the path chart's x axis is cumulative time at each checkpoint, from the
instrumented pass, never from the timed loop: `TimedSearch.run_instrumented_stages`
(`cpp/src/timed_search_stages.cpp`) runs `run_query_probed_stages`
(`cpp/src/probed_query.cpp`), which reads a clock at the end of each checkpoint (its stage,
features and decision). The path is the plain staged search over the whole grid; its work
at every checkpoint must equal the cached trace's. Each method's marker is its own
instrumented run's total time, and every run must stop where the checked live search did,
or the server refuses. Medians of 30 runs in rotated order; warm caches, not a quiet
machine, and a little slower than the timed loop (the table's times, 100 runs of
`TimedSearch.run_pass`). `run_query_probed`, used by the `timed` and `overhead` steps, is
the same template with the checkpoint clocks compiled out.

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
Every fresh page load starts with a 64 px icon rail. The orange diamond toggles a 232 px
drawer with labels. Below 1100 px the drawer opens over the page. Results opens on All queries. Search the group’s members by text or ID, or draw one with Random. The left card shows its path and decisions. The right card compares the group’s methods with each record’s plain-search reference. Time / Distances changes both cards and the published whole-benchmark comparison below. A 404 for the groups export enables the legacy saved-replay view.

On Results, A, T, H, S (Later stop), L and E select groups and I opens the group and sampling guide. On both Results and Live Search, 1 to 6 select targets, M switches the measurement mode and G selects the next graph.

Live Search opens empty. Choose a sample, enter a test query ID, or type supported custom text, then press Search or Enter. The optional difficulty filter selects the curated sample list. When the curated file is missing, the list shows the current category's members. Random sample draws from the full membership of the selected category for the active graph and target. No filter uses the All group. A draw outside the curated list appears as a temporary option. Random sample fills the draft for Search to submit.

After a search, changing the target reruns the same submitted query. The result cards stay open, keep their method choices and scroll position, and show "Updating · showing <old target>" until the new answer arrives. Answers for a target that is no longer active are never shown. An edited or unsent draft is not searched until Search is pressed. A successful test-query search sets Difficulty from the query's membership at that graph and target: the current category if the query belongs to it, otherwise the first one in display order that holds it, otherwise No filter. Typed text uses No filter.

On Results, every available group opens on a query: its representative (always a member of the group in `bb.groups/1`), or its first member by test index when it has none. The note above a search path gives the time difference on this laptop (when timings exist), the distance difference and both recalls. On Live Search that time is labelled "live, this laptop", and its info note says live timings vary with machine load while the saved timing on Results is measured the same way.

The group comparison lists every method at every target. A tuned rule with no timed row, or no rule, follows the numeric rows with its plain reason on the row ("Not timed (rule on the at32 grid)", "Unavailable · no rule chosen at this target"). The tuning notes of the best tuned one-shot and the one-shot at its per-target cap quote the same-night pair with Budget Beam from the groups file (`groups.all.at_target[method].pair_vs_budget_beam`), from Budget Beam's side in the active Time / Distances mode, or the reason there is none.

Ranked results and Search walk start collapsed. The walk opens at the final expansion. Use the slider or Previous and Next to step through provisional rankings and see each method stop. Hollow rings mark provisional results and triangles mark returned true neighbours at each method's stop. The path chart and method table follow.

## Honesty rules (as in `demo/README.md`)

- Records are copied, never computed: every recorded value carries its path and commits.
- Live is labelled live, and live numbers never appear on Results or Overview.
- One decision code path: stops come from the C++ policies; live and replay must agree.
- Half-A knobs, half-B queries; picks by stored rule; losses drawn as losses; out-of-range
  and untimed rows kept and labelled.
- Never run the live search during a quiet run: loading uses every core and the live
  search times queries.
