# Budget Beam app (task U1)

The demo grown into an app: a left navigation drawer and five pages. It replaces the one
screen of `demo/web` and `demo/serve.py`; the export, the live search and their checks
stay in `demo/` (`export.py`, `live.py`, ...), imported by the server.

| Page | What it shows | Where the numbers come from |
| --- | --- | --- |
| Overview | What Budget Beam is; headline time speedups at 0.95 and 0.97 on every graph with the paired ratio over the best other rule | copied from `results/<exp>/pareto/` by the server (`app/server/overview.py`) |
| Results | The fixed screen. Left: one held-out query replayed (picks, path chart, decision strip, method table). Right: recorded speedups at exactly the target and the authors' code | the export (counted, the same in every run) and the records it copied (`demo/recorded.py`). Nothing on this page is live |
| Live search | Any half-B query searched now by every method: path chart, decision strip, method table with live times | the server's live answer only (`demo/live.py`), labelled "live, this laptop" |
| Load test, Lab | "Coming soon" | nothing |

## Commands

```
export BUDGET_BEAM_DATA=/path/to/data      # the folder with the experiment caches and demo/<exp>.json
# install (needs the network once; the app never does)
python -m pip install -r app/requirements.txt
(cd app/web && npm ci)
# build: the core (for the live search's checkpoint clocks) and the web app
make build
(cd app/web && npm run build)
# the exports, if missing or stale (counted, nothing timed; never during a quiet run)
PYTHONPATH=python python -m demo.export --exp msmarco1m      # also msmarco1m_nsg, msmarco1m_vamana, gist1m
# run on http://127.0.0.1:8770 (loads msmarco1m's live engine at start; --load '' for none,
# --no-live for the build, the exports and the records only; --port to move it)
PYTHONPATH=python python -m app.server
# test: server and live search (Python, synthetic data), then the app (Playwright, the
# installed Google Chrome; PW_CHANNEL=chromium after `npx playwright install chromium`)
PYTHONPATH=python python -m pytest app/tests demo/tests -q
(cd app/web && npm run build && npx playwright test)
# develop: Vite on :5173, proxying /api and /data to the server on :8770
(cd app/web && npm run dev)
```

The Playwright run starts the server itself (or reuses one answering `/api/health` on port
8770; `APP_PORT` moves both), reads the real exports, records and caches, checks every page
at 1280 x 720, 1440 x 900 and 1920 x 1080 with the drawer open and closed (no overlapping
boxes, no sideways page scroll), and saves screenshots at 1440 x 900 to
`$BUDGET_BEAM_DATA/app/shots/` (`overview.png`, `results.png`, `results_full.png`,
`live.png`, `live_full.png`, `load-test.png`, `lab.png`). It loads msmarco1m and
msmarco1m_nsg's live engines in turn (a few minutes in all).

## Server (`app/server`)

FastAPI under uvicorn, bound to 127.0.0.1 only; no docs pages (they load scripts from a
CDN), no network at run time, and it writes nothing (no records, caches or exports; a test
checks `results/` and the data folder are untouched). One experiment's live engine is held
at a time, loaded read-only in the background; the app shows the progress.

- `GET /api/health`, `GET /api/overview`, `GET /data/index.json`, `GET /data/<exp>.json`
- `GET /api/experiments` (the engine state; with an experiment loaded its half-B indices)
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
right-aligned in their own columns. Colours: background #FAFAF7, ink #1A1A1A, Budget Beam
#D55E00 (the one accent), fixed ef #0072B2, one-shot family #009E73 (tuned hollow), recall
target #CC79A7, patience #999999, oracle black dashed, the authors' code #56B4E9 squares.
The drawer is a 64 px icon rail when closed and 232 px with labels when open; below 1100 px
it opens over the page. Results puts its two cards side by side from 1800 px.

Keys: on Results A, T, H, L, E, R pick the query, I the records popover; on Live search
T, H, L, E, R; on both 1 to 6 the targets, M Time | Distances, G the next graph. Markers no
longer slide on a target change (Plot redraws the chart).

## Honesty rules (as in `demo/README.md`)

- Records are copied, never computed: every recorded value carries its path and commits.
- Live is labelled live, and live numbers never appear on Results or Overview.
- One decision code path: stops come from the C++ policies; live and replay must agree.
- Half-A knobs, half-B queries; picks by stored rule; losses drawn as losses; out-of-range
  and untimed rows kept and labelled.
- Never run the live search during a quiet run: loading uses every core and the live
  search times queries.
