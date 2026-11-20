# Budget Beam · project context for UI work

For ChatGPT (UI planner and reviewer) and Codex (UI builder). Written by Claude, November 20, 2026. Lives in the repo at `docs/PROJECT_CONTEXT_FOR_UI.md` and in the ChatGPT project files. The current work order is `docs/UI_ROUND2_PLAN.md`.

## 1. The project

- **Who:** Sammarth (GitHub `sammarth-kapse`) with Saksham and Jeevesh, UW–Madison CS 839, two-month course project.
- **Repo:** `~/Code/budget-beam` on Sammarth's Mac (M1 Pro). Data: `~/bb-data` (`BUDGET_BEAM_DATA`). Python only through `./.venv/bin/python`.
- **Dates:** talk freeze **Nov 25**; presentations Dec 1–8; last quiet benchmark run Dec 4; report Dec 9.
- **State:** all experiments are finished. What remains: the app for the talk, figures, slides, report.

## 2. Budget Beam in plain words

Vector search on a graph (HNSW, NSG, Vamana) walks from node to node, keeping a list of the best candidates. A bigger list finds more of the true nearest neighbours but computes more distances. **Fixed ef** (plain search) uses the same list size for every query.

**Budget Beam** pauses at checkpoints. A small tree model predicts how much recall the query would gain by searching further. The search continues only while that gain per unit of extra work is worth one shared **price**. One price for all queries means easy queries stop early and hard queries search longer, so the work goes where it buys the most recall, for a target **mean** recall over all queries.

Terms the UI uses:

| Term | Meaning |
| --- | --- |
| recall@10 | share of the 10 true nearest neighbours a search returned (tie-aware: an item as close as the 10th true neighbour counts) |
| target / mean recall | the average recall over all test queries a method is set to reach: 0.90, 0.92, 0.95, 0.97, 0.98, 0.99 |
| distances | distance computations, the counted work of a search |
| time | measured search time |
| fixed ef | plain search with one fixed list size |
| fixed ef (matched) | the fixed list size whose mean recall over all test queries matches Budget Beam's at that target |
| one-shot (LAET-style), recall target (DARTH-style), patience | other stopping rules we re-implemented on the same code |
| tuned one-shot | one-shot with settings tuned per target on calibration queries (the strongest rival we found) |
| oracle | a bound that sees the true recall; not a real method |
| authors' code | the original DARTH, DARTH+ and LAET code on their own graph; compared only with their own plain search |
| test queries | 2,500 queries per graph never used to train or tune anything. **Use this phrase in the UI**, never "half-B" or "held-out" |
| calibration queries | the other 2,500 queries, used only to set each method's knob |

## 3. Results in one screen (numbers to keep consistent)

- **Headline (quiet-machine records):** time speedup over the fastest plain search at exactly equal mean recall, 0.95 / 0.97: MS MARCO HNSW **1.33× / 1.53×**, NSG **1.41× / 1.57×**, Vamana **1.18× / 1.49×**; GIST1M HNSW **1.12× / 1.17×**. Distances over fixed ef: 1.39× / 1.60×, 1.45× / 1.63×, 1.19× / 1.50×, 1.15× / 1.20×.
- **Against other untuned rules:** faster in 14 of 21 cells, marginally in 2, tied in 3, undetermined in 2.
- **Against the strongest rival (one-shot tuned per target): level in time** almost everywhere (3 wins, 1 marginal, 12 ties, 3 small losses at 0.90–0.92, 3 unknown over 22 cells). Budget Beam still needs 5–9% fewer distances at 0.95. Why: Budget Beam costs about 6% more time per distance (resumable search and the model).
- **Thesis (accepted):** "Budget Beam beats plain search by 1.1× to 1.6× at equal recall and every default rule; a one-shot rule tuned per target on calibration data matches it in time (2–3% faster at 0.90–0.92), while Budget Beam still needs 5–9% fewer distances at 0.95; the gap is Budget Beam's ~6% extra time per distance."
- Nothing at 0.98–0.99; small at k = 100.

Wording rules for any screen text:
- Never "state of the art", "outperforms DARTH" (say "as run here"), "consistently", "significantly" without an interval, "up to 1.6×" alone.
- Verdict words come from the records: win (interval above 1), marginal win, tie (interval holds 1), loss, unknown (no interval), out of range.
- Losses and out-of-range rows are always shown, never hidden.
- Never put milliseconds from two codebases side by side.
- Live numbers from this laptop are always labelled "this laptop" and never mixed with quiet-machine records.
- The UI copies numbers from the data. It never computes a new statistic, threshold, group or stop rule. Missing data shows an explicit "unavailable" with the reason.

## 4. The app

Local only: FastAPI on `127.0.0.1:8770` serving a React + TypeScript + Vite + Tailwind + Radix (shadcn style) + Observable Plot frontend. One graph loaded at a time for live search (GIST1M needs ~5 GB).

| Page | What it is for |
| --- | --- |
| **Overview** `/` | The idea in one picture, the headline table, links |
| **Results** `/results` | Recorded results. Group selector (All, Hard, More work or lower recall, Easy, Typical savings) and graph and target selectors. Left: one query's search path with saved or extra work. Right: methods compared within the group. Below: the published whole-benchmark comparison with tuned rivals and the authors' code |
| **Live Search** `/live` | Search one query now: a test query (by text) or typed text (MS MARCO). Ranked passages, the search walk, the path chart and decisions, the method table |
| Load test, Lab | Placeholders (later; Lab is not in the talk) |

Graphs: MS MARCO 1M with HNSW, NSG, Vamana (text passages); GIST1M with HNSW (image descriptors, no text). Targets 0.90–0.99.

**Talk demo order (decided):** Results All → Hard → published comparison → Live Search, test query #2193 "define seasickness" (Budget Beam finds 10 of 10 true neighbours; fixed ef (matched) finds 5 of 10), then its search walk.

## 5. Data the UI reads (owned by Claude; details in `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md`)

| Source | Gives |
| --- | --- |
| `GET /data/<exp>.json` | the demo export: settings per target, 30–39 saved example queries, the published records (`targets[t].recorded`) |
| `GET /data/groups/<exp>.json` (schema `bb.groups/1`) | group membership for every test query, per-query numbers, group means, ratios; after round 2 Step 1 also `at_target` (time and distances at exactly the target from the quiet-run records) and `query_text` |
| `GET /data/replays/<exp>/<id>.json` (round 2 Step 1) | any test query's path, stops, decisions and warm-cache timings, same shape as an export query |
| `GET /api/query?exp=&target=&query=` | live search of a test query: methods, path, decisions, ranked results, exact list, text |
| `POST /api/search` | live search of typed text (MS MARCO) |
| `GET/POST /api/walk` (round 2 Step 2) | each method's visited nodes in order, with 2D coordinates |
| `GET /api/overview`, `/api/experiments`, `POST /api/load` | Overview numbers, live engine state, loading |

Group meanings: **Hard** = Budget Beam searched longer than fixed ef (matched) and found more true neighbours. **More work or lower recall** = it computed more distances or found fewer (each query counted once; Hard queries usually also count as more work). **Easy** = the quarter of queries a plain search finishes with the least work. **Typical savings** = the middle half by distances saved. These groups describe outcomes, so a group ratio describes those queries, not a kind of query; say so near the chart.

## 6. Look and feel (already in place, keep it)

Dark graphite theme on all pages; warm orange for Budget Beam and primary actions; fixed ef blue; one-shot family green (tuned = hollow markers); recall target pink; patience slate; oracle dashed; authors' code cyan squares. IBM Plex Sans and Mono, tabular numbers right-aligned, at most three text sizes, rounded cards, generous spacing. Collapsed icon rail with the orange diamond toggle. Keyboard focus visible, reduced motion respected. Readable from the back of a room at 1920 × 1080; no overlaps from 1280 × 720 up.

## 7. How we work

| Who | Owns |
| --- | --- |
| Sammarth | decisions, running steps, carrying results between chats |
| Claude chat | master plan, Claude Code prompts, checking numbers and research wording |
| Claude Code | search, data, backend: `demo/`, `app/server/`, `app/tests/`, `python/`, `cpp/`, `docs/CLAUDE_*.md` |
| ChatGPT | UI plan and review: turns each Codex step of the round plan into one Codex prompt, reviews the result |
| Codex | UI: `app/web/`, `docs/UI_CONTEXT.md`, `docs/UI_HANDOFF.md`, `docs/UI_REDESIGN.md` |

Rules:
1. One agent works in the repo at a time. Each code step ends with a commit by path, a push and `git status --short` empty.
2. Codex never edits backend files; Claude Code never edits `app/web/`. A UI need for new data goes to `docs/CLAUDE_UI_DATA_REQUESTS.md` (dated entry: graph, target, group or query, what is needed or expected vs observed) and to the Claude chat.
3. Codex's sandbox usually cannot launch a browser. Browser tests and screenshots run in macOS Terminal: `BUDGET_BEAM_DATA="$HOME/bb-data" PW_CHANNEL=chrome APP_PORT=18772 APP_SHOTS_DIR=<folder> npm --prefix app/web run e2e`. If Codex asks for approval to run the browser outside its sandbox, Sammarth may approve it.
4. Python only via `./.venv/bin/python`. Never during a quiet benchmark run.
5. After each milestone Codex updates `docs/UI_HANDOFF.md`: what changed, how it was checked, what remains.

## 8. History (what changed recently)

| When | What |
| --- | --- |
| Nov 18–19 | D3 demo screen; U1 five-page app (Claude Code); dark graphite theme, navigation rail, Results groups and Milestone A layout (Codex) |
| Nov 20 night | Claude delivered the groups data (`bb.groups/1`), Live Search ranked results with exact neighbours and passage text, typed MS MARCO search; all checked on the Mac (backend 57 tests, core 520 tests pass). Codex integrated group charts and ranked results (577 Python tests; browser screenshots still pending) |
| Nov 20 (user feedback) | Round 2: per-query saved-work chart back on Results with a query picker; drop the recall chart; time for both charts; "test queries" wording; Overview cleanup; Live dropdown with text only, collapsible results and search walk, passage shown once, method pickers with defaults. See `docs/UI_ROUND2_PLAN.md` |

## 9. Review checklist for any UI change

- Every number on screen comes from a named data field; nothing computed in the browser beyond formatting and simple selection.
- Group, graph, target and mode changes update everything that depends on them; stale responses never replace current ones.
- Unavailable, empty, out-of-range and loss states are shown with a reason.
- "this laptop" vs "quiet-machine records" is labelled wherever a time appears.
- Words: test queries; fixed ef (matched); at exactly <target> mean recall.
- 1280 × 720, 1440 × 900, 1920 × 1080: nothing overlaps; keyboard focus and reduced motion work.
- Tests updated; build passes; git clean after commit.
