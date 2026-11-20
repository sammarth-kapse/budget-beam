# Budget Beam UI · Round 2 plan

Written November 20, 2026 by Claude (master planner). Talk freeze **November 25**. This file is the work order for round 2. It lives in the repo at `docs/UI_ROUND2_PLAN.md` and in the ChatGPT project files.

## Who does what

| Who | Role in this round |
| --- | --- |
| **You** | Run the steps in order, one at a time. Paste prompts. Run the browser check in Terminal. Carry results between chats. |
| **Claude chat** (Claude project) | Master planner. Writes this plan and the Claude Code prompts. Checks numbers, data and research wording after each milestone. |
| **Claude Code** (in Terminal, on the Mac) | Search, data and backend code. Commits its own files. |
| **ChatGPT** (ChatGPT project) | UI planner and reviewer. Turns each Codex step below into a final Codex prompt with its design choices. Reviews Codex's result and screenshots. |
| **Codex** | Builds the UI (`app/web/`), UI tests and UI docs. Commits its own files. |

Rules for every step:
- **One agent at a time** in the repo. Start a step only when the previous one has committed.
- **Git ends clean.** Every Claude Code and Codex step ends with `git status --short` printing nothing, then a push. Chat apps never edit or commit code.
- **Not during a quiet run.** Nothing here runs a quiet benchmark.
- If a step fails, stop and bring the output to the Claude chat (data, search or numbers) or the ChatGPT chat (UI).

## What you asked for, and where it is handled

| Your request | Step |
| --- | --- |
| Results: bring back the per-query "saved work" graph and let me pick any query | Step 1 (data for all 2,500 queries), Step 3 (UI) |
| Results: drop the recall-vs-distance chart | Step 3 |
| Results: Time and Distances for both charts (right chart has no time today) | Step 1 (group timing from the quiet-run records), Step 3 |
| No "half-B" wording; say "test queries" | Step 1 (data text), Step 3 (UI text) |
| Overview: remove the Record column, explain "paired ratio", full-width intro and note | Step 3 |
| Live: dropdown shows query text only (no numbers) | Step 1 (texts for every test query), Step 5 |
| Live: show the full query text, subdued, or in the search box | Step 5 (ChatGPT decides; recommendation below) |
| Live: ranked results collapsed by default | Step 5 |
| Live: a graph of how each method walked the graph, collapsed by default; Budget Beam always on the left, another method on the right (default fixed ef) | Step 2 (search-walk data), Step 5 (UI) |
| Live: expanded passage shows the text twice | Step 5 |
| Method picker for the path chart and ranked results, defaults on refresh | Step 5 (and Step 3 for the Results path chart) |

## The steps, in order

### Step 0 · Commit what exists (Claude Code, Sonnet 5.5, medium · ~10 min)
Today about 90 files are uncommitted: Codex's UI work, my backend work, docs. This step commits them in tidy groups so every later step starts clean. Nothing is changed, only committed.

Paste into Claude Code (from `~/Code/budget-beam`):
```
Read CLAUDE.md and AGENTS.md. Task: make the git tree clean by committing the existing
uncommitted work in logical commits. Change no file's content except .gitignore.
1. Show `git status --short` and `git diff --stat`. Run
   `./.venv/bin/python -m pytest demo/tests app/tests -q` and `npm --prefix app/web run build`.
   If either fails, stop and print the failure; commit nothing.
2. Never commit `.claude/settings.local.json`; add that path to .gitignore.
3. Commit by path, in this order, one commit each, clear messages:
   a. dev tooling and interpreter paths: Makefile, CMakeLists.txt, README.md, CLAUDE.md,
      docs/ABLATIONS.md docs/DATA.md docs/DESIGN.md docs/DIAGNOSIS.md docs/PLAN.md docs/V2.md,
      python/, scripts/ (except scripts/ui_backend_closeout.sh), .vscode/, .gitignore
   b. backend for the app: demo/ (incl. demo/fixtures/), app/server/, app/tests/,
      scripts/ui_backend_closeout.sh
   c. frontend: app/web/ (source, tests, config; never dist/ or node_modules/), app/README.md
   d. coordination docs: AGENTS.md, docs/UI_*.md, docs/CLAUDE_*.md,
      docs/PROJECT_CONTEXT_FOR_UI.md, docs/UI_ROUND2_PLAN.md
   If a changed file fits none of these, stop and ask me.
4. `git status --short` must print nothing. Push to origin main.
Print the commits (hash, message, file count) and the final `git status`.
```

### Step 1 · Results data: every query, and time for the group charts (Claude Code, Opus 5.5, high · 1–2 h, mostly waiting)
What it gives you:
- **Per-query graph for any test query.** Today only 30–39 saved example queries per graph have a search path and timings. This step saves the path, every method's stop and the warm-cache timings for **all 2,500 test queries**, so the Results path chart can show any query in a group.
- **Time for the right chart.** The quiet-run benchmark already saved each query's time for every method (5 timed passes). The group chart will use those records, at exactly the target recall, restricted to the group's queries. A built-in check: for "All queries" the numbers must equal the published record (for example 1.33× at 0.95 on MS MARCO HNSW).
- **Query texts** for every MS MARCO test query, so dropdowns show text.
- **Plain wording**: "test queries" instead of "half-B / held-out".

Paste into Claude Code:
```
Read CLAUDE.md, AGENTS.md, docs/EVAL.md, docs/CLAUDE_TO_CODEX_UI_HANDOFF.md,
docs/UI_ROUND2_PLAN.md (Step 1), demo/README.md, demo/export.py, demo/groups.py,
demo/probe.py, demo/text.py, python/budget_beam/experiments/pareto.py,
python/budget_beam/experiments/saved_timings.py and python/budget_beam/evaluate.py.
Execute Step 1 below, nothing else.

Step 1: Results data for round 2 (backend only; app/web is Codex's).
A. Replay store for every test query. New `demo/replays.py`,
   `PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp <exp>`: for EVERY half-B query,
   one JSON file $BUDGET_BEAM_DATA/demo/replays/<exp>/<test_index>.json with exactly the shape
   of an export `queries[]` entry (path, checkpoints, rules[target][method] for every method,
   decisions, probe), reusing export.py's functions so nothing is re-implemented. Probes use the
   instrumented pass as export.py does; choose the run count per query so that msmarco1m takes
   at most ~20 min (report the count; record it in each file and an index file); label as
   "warm cache, this laptop, not a recorded result". The counted fields of the export's stored
   queries must equal the new files exactly (assert). Write an index
   $BUDGET_BEAM_DATA/demo/replays/<exp>/index.json (test indices, run count, date, commit).
   Server: `GET /data/replays/<exp>/<test_index>.json` (read-only, 404 with the generate
   command when missing; refuse non-numeric ids). Works with --no-live.
B. Group comparison at exactly the target, from the quiet-run records. Read
   $BUDGET_BEAM_DATA/<exp>/pareto_timings.npz, tuned_timings.npz and
   tuned_caps_timed_timings.npz (saved_timings.py). For each target, group (bb.groups/1
   membership, unchanged) and method with a committed curve record: place each method at the
   operating point the committed record uses for "exactly the target mean recall over all test
   queries" (pareto.py's estimator; same bracketing knobs and interpolation weights, computed
   on all queries), then take the group's mean time and mean distances there, and the ratio
   over the record's own plain-search denominator (fixed ef in the same passes). Intervals:
   the record's resampling procedure restricted to the group's queries (same seed, draws,
   passes), only for groups of >= 20 queries. HARD CHECK: for group "all" every estimate equals
   the committed record's time and distance estimate (to 1e-9) and, where the procedure is the
   same, its interval; stop with a clear error if not. If a record's denominator is a library
   reference with no saved per-query timings, mark that method's group time "unavailable" with
   the reason. Add the result as `targets[t].groups[g].at_target = {"time": {...},
   "dist": {...}, "recall": {...}, "source": ..., "denominator": ...}` per method, additive
   within bb.groups/1; keep `vs_fixed_matched`. Remove the "time unavailable" status where time
   now exists.
C. Query texts: add `query_text` {test_index: text} for MS MARCO experiments to the groups
   file (from demo/text.py's verified file; absent for GIST1M, with a reason).
D. Wording in every user-visible string the backend writes (groups rules, notes, labels):
   say "test queries (never used to train or tune)" instead of half-B or held-out.
E. Regenerate the four groups files and the fixtures (demo/fixtures.py; add one replay
   fixture and one at_target slice). Update docs/CLAUDE_TO_CODEX_UI_HANDOFF.md (a dated
   section: new endpoints, fields, real example values, checks) and the status table in
   docs/CLAUDE_UI_DATA_REQUESTS.md.
Run order: tests first; then groups for all four; then replays for msmarco1m and report its
run time; if under 25 min, run the other three in the background with a log and wait for them,
otherwise print their commands for me. The instrumented probes are allowed here (labelled
warm-cache, never recorded results); start no quiet or loaded run.

Rules: keep `make test` green and add a test for new behaviour; follow the invariants in
CLAUDE.md and the protocol in docs/EVAL.md; do not change the default configuration; keep
results exhaustive (never drop or filter rows); do not start timed or loaded runs yourself
(the warm-cache probes above excepted); never write to results/ or into a prebuilt experiment
folder. When done, commit by path (demo/, app/server/, app/tests/, docs/CLAUDE_*.md only) and
push; `git status --short` must be empty. Then print (1) a short summary of what changed,
(2) the exact commands I should run and (3) "Evaluation impact": could this inflate or deflate
any result, and which cached results it invalidates.
```
After it finishes: bring its summary to the Claude chat. I check the numbers before Codex uses them.

### Step 2 · Search-walk data for the Live page (Claude Code, Opus 5.5, high · ~1 h)
What it gives you: for one query, the list of graph nodes each method visited, in order, with their distance to the query, how many true neighbours were found so far, where the method stopped, and 2D coordinates so the UI can draw the walk. Budget Beam and the other method share the same coordinates, so the two drawings line up.

Paste into Claude Code:
```
Read CLAUDE.md, AGENTS.md, docs/UI_ROUND2_PLAN.md (Step 2), cpp/include/bb/searcher.h,
cpp/bindings/module.cpp (expansion_order, search), demo/live.py, demo/hits.py and
app/server/main.py. Execute Step 2 below, nothing else.

Step 2: the search walk for Live Search (backend only).
A. Core: a new binding that runs ONE query with a schedule and policy exactly as
   `_core.search` does and also returns the step log of every stage (StepLog: each expanded
   node with its distance, cumulative distance count and top-k hits so far) plus the stage
   index of each expansion. New code only; the timed loop and existing functions stay
   untouched. Test (synthetic space): for every policy and several knobs, the new function's
   final list, stop stage, work and top-k equal `_core.search` exactly.
B. `demo/walk.py`: for a loaded experiment, target, query (test index or typed text, as
   demo/live.py) and a list of methods: each method's ordered expansions {step, node id,
   distance, distances so far, hits so far, stage}, its stop, final top-k and the exact
   top-k; `discovered_by` for each expanded node (the earliest previously expanded node whose
   bottom-layer neighbour list contains it; null for the entry); edges between shown nodes
   from the bottom layer; and 2D coordinates for every shown node and the query from one PCA
   fitted on the union of all shown nodes' vectors (deterministic signs; labelled "a 2D
   projection, distances are not to scale"). Limit: if a method expands more than 3,000 nodes,
   keep every node but say so.
C. Server: `GET /api/walk?exp=&target=&query=&methods=budget_beam,fixed_matched` and
   `POST /api/walk` with {experiment, target, text, methods}; live engine required (409/503
   as /api/query); 422 if the walk's stop or top-k differs from the checked search.
   Add `walk: true` to the live capabilities.
D. Fixtures: demo/fixtures/walk_msmarco1m_0.95_2193.json (budget_beam + fixed_matched) via
   demo/fixtures.py --walk. Document the endpoint, fields and an example in a dated section of
   docs/CLAUDE_TO_CODEX_UI_HANDOFF.md.

Rules: keep `make test` green and add a test for new behaviour; follow the invariants in
CLAUDE.md and the protocol in docs/EVAL.md; do not change the default configuration; keep
results exhaustive (never drop or filter rows); do not start timed or loaded runs yourself;
never write to results/ or into a prebuilt experiment folder. Run `make build` after the C++
change. When done, commit by path (cpp/, python/budget_beam/ only if a binding wrapper is
needed, demo/, app/server/, app/tests/, docs/CLAUDE_*.md) and push; `git status --short` must
be empty. Then print (1) a short summary, (2) the exact commands I should run and
(3) "Evaluation impact".
```
After it finishes: bring its summary to the Claude chat.

### Step 3 · Results and Overview UI (ChatGPT → Codex)
1. In the ChatGPT project, start a new chat. Attach the latest `docs/UI_HANDOFF.md` and `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md`. Say: **"Prepare the Codex prompt for Step 3 of UI_ROUND2_PLAN.md."**
2. Paste ChatGPT's prompt into Codex.

What Step 3 must deliver (ChatGPT adds the visual design):
- **Results, left chart = the per-query "saved work" path chart** (the one from Milestone A): one query's search path, where each method stopped, the hatched saved or extra stretch, and the decision strip under it. A **query picker** lists every query in the selected group (MS MARCO: the query text; GIST1M: "image descriptor #id"), with a Random button; default = the group's representative query. Data: `/data/replays/<exp>/<id>.json`; fall back to the export's saved queries if that file is missing.
- **Results, right chart = method comparison for the group**, dot and interval per method, Time or Distances by the toggle, from `at_target`. Title says the group and its size, and "at exactly <target> mean recall on all test queries, quiet-machine records". For "All queries" it shows the same numbers as the published comparison.
- **Remove** the recall-vs-distance chart. Keep the published whole-benchmark section below, with tuned rivals, the authors' code block and provenance in the info popover.
- **Time / Distances toggle changes both charts.** Left chart in Time mode is labelled "this laptop, warm cache"; right chart is quiet-machine records.
- **Path chart method markers**: defaults Budget Beam and fixed ef (matched; if there is no match at this target, fixed ef at its calibrated setting). Other methods addable from a legend. Defaults come back on reload (nothing stored).
- **Words**: "test queries", never "half-B" or "held-out".
- **Overview**: drop the "Record (made at · committed in)" column (provenance stays in a tooltip or info popover). Rename "Paired ratio" to **"vs. best other rule"** with a one-line note: "How much faster Budget Beam is than the fastest other untuned stopping rule at the same recall, on the same queries (1.21× = 21% faster)." Lay out the intro and the footnote across the full card width, short and well spaced.
- Tests updated; commit by path; clean tree.

### Step 4 · Browser check and review (you, then ChatGPT and Claude)
Run in Terminal (stop any running app server first):
```sh
cd ~/Code/budget-beam && BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 \
  APP_SHOTS_DIR="$HOME/bb-data/app/shots/r2-results" npm --prefix app/web run e2e 2>&1 | tee /tmp/bb-e2e-r2-results.log
```
Then: attach the screenshots from `~/bb-data/app/shots/r2-results/` and the last 40 lines of the log to the ChatGPT chat ("review Step 3"). Tell the Claude chat "Step 3 done" so I check the numbers and wording. Fix-ups go back to Codex as a short prompt from ChatGPT.

### Step 5 · Live Search UI (ChatGPT → Codex)
Same flow as Step 3: new ChatGPT chat or the same one, "Prepare the Codex prompt for Step 5".
What Step 5 must deliver:
- **Query picker shows text only** (from `query_text`); the test-query number is not in the list. Recommendation (ChatGPT may decide otherwise): the chosen query's text fills the search box; a small grey tag under it says "Test query #3391". Editing the text switches to typed search (when available).
- **Ranked results collapsed by default**, expandable; method switcher defaults to Budget Beam; exact list labelled separately.
- **Passage text shown once**: a short preview when collapsed, the full text when expanded (no truncated copy above the full one).
- **Search-walk view** (Step 2 data), collapsed by default. Left panel always Budget Beam; right panel has a method picker, default fixed ef (matched; fixed ef at its calibrated setting where there is no match). Same coordinates and scales on both sides. ChatGPT chooses the visual design and library (it may use sigma.js/graphology, deck.gl, Observable Plot or d3; it must handle ~3,000 points smoothly, show visit order, the stop point, true neighbours found, and work without animation when reduced motion is on). The user will critique it later.
- **Path chart method picker** as on Results: defaults Budget Beam + fixed ef (matched), reset on reload.
- Tests updated; commit by path; clean tree.

### Step 6 · Browser check and review
As Step 4 with `APP_SHOTS_DIR="$HOME/bb-data/app/shots/r2-live"`.

### Step 7 · Final checks before the talk (Claude chat, then Codex)
I check every number and sentence on the screens against the records, finish the demo script, and write the video step (Playwright recording of the demo path at 1920 × 1080).

## Decisions already made (do not reopen without the user)
- Demo order for the talk: **Results All → Hard → published comparison → Live Search, query #2193 "define seasickness"** (Budget Beam finds 10 of 10 true neighbours; matched fixed ef 5 of 10), then its search walk.
- Group definitions (bb.groups/1): All, Hard, Later stop, More work or lower recall, Easy (revised: least plain-search work), Typical savings. See the handoff, section 2.3.
- Default comparison method everywhere: **fixed ef (matched)**; where there is no match at a target, fixed ef at its calibrated setting, labelled.
- Results works with live search off. Live numbers are labelled "this laptop".
