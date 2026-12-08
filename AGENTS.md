# Budget Beam

Budget Beam is a CS 839 course project: adaptive early stopping for graph vector search. All experiments are finished; the app is being prepared for a talk (freeze Nov 25, 2026).

## Read first

1. `docs/PROJECT_CONTEXT_FOR_UI.md`: what the project is, the result numbers, the wording rules, who owns what.
2. `docs/UI_ROUND2_PLAN.md`: the current work order. Do only the step you were given.
3. `docs/UI_HANDOFF.md`: the latest UI state. Update it after each milestone with what changed, how it was checked and what remains.
4. `docs/CLAUDE_TO_CODEX_UI_HANDOFF.md`: Claude's data and backend contracts (groups, replays, Live Search results, search walk) and review findings. Real fixtures are in `demo/fixtures/`.
5. `docs/UI_CONTEXT.md`, `app/README.md`; project-wide research notes in `CLAUDE.md`.

## Ownership and rules

- Codex owns the frontend: `app/web/`, `app/README.md`, `docs/UI_CONTEXT.md`, `docs/UI_HANDOFF.md`, `docs/UI_REDESIGN.md`. Claude owns search, data and backend: `demo/`, `app/server/`, `app/tests/`, `python/`, `cpp/`, `docs/CLAUDE_*.md`. Do not edit the other side's files. If the UI needs data that does not exist, add a dated entry to `docs/CLAUDE_UI_DATA_REQUESTS.md` (graph, target, group or query; what is needed, or expected vs observed) and show the UI state as unavailable.
- November 30, 2026 (user decision): for task UI-3, Claude Code may edit `app/web/` as well as its own backend files.
- The UI shows the data's own values. Never compute a new statistic, threshold, group or stop rule in the browser. Missing data is shown as unavailable with the reason; losses and out-of-range rows are always shown.
- Screen words: "test queries" (never half-B or held-out), "fixed ef (matched)", "at exactly <target> mean recall". Recorded numbers on Overview and Results come only from committed records. Live numbers appear only on the Live page and the search walk, are never shown beside or mixed into recorded results, and keep a short "live, this laptop" label where they appear. Never put milliseconds from two codebases side by side.
- Keep the look: dark graphite, warm orange for Budget Beam, method colours and shapes, IBM Plex, tabular numbers; no overlaps from 1280 x 720 up; keyboard focus and reduced motion work.
- Never write to `results/` or into experiment folders under `$BUDGET_BEAM_DATA`. Never run anything during a quiet benchmark run.
- One agent works in the repo at a time. Before editing, check `git status` and `git diff`; never revert work you did not make.
- Finish every task by running the relevant tests and the production build, updating `docs/UI_HANDOFF.md`, committing by path (only files your task owns), pushing, and confirming `git status --short` is empty. Say plainly which checks could not run and give the command.

## Development commands

Run Python through the checkout’s `.venv/bin/python` for the backend, scripts, tests and dependency installation. Use an explicit path regardless of terminal activation. If the interpreter is missing or broken, report it before making environment changes. The existing virtual environment is untracked.

- Install dependencies with `./.venv/bin/python -m pip install -e . -r requirements.txt -r app/requirements.txt` and `npm --prefix app/web ci`.
- Build with `make build` and `npm --prefix app/web run build`.
- Set `BUDGET_BEAM_DATA` to the existing export and cache directory. Start the backend from the repository root with `./.venv/bin/python -m app.server` and the Vite development frontend with `npm --prefix app/web run dev`.
- Run Python tests in the normal Codex sandbox with `./.venv/bin/python -m pytest tests app/tests demo/tests -q`.
- Run browser tests with `npm --prefix app/web run e2e`. It builds the frontend and launches the backend using the project interpreter. Pass Playwright filters after `--`. Use the current command in [the app guide](app/README.md#browser-tests-on-macos) when following historical UI handoffs.

## macOS browser and GUI verification

The November 19 crash reports for Chrome, Firefox, Playwright WebKit and Python hosting QtWebEngine show `SIGABRT` in HIServices `_RegisterApplication` under VS Code/Codex. Ordinary Python runs inside the sandbox. Installed Chrome previously ran the full Step 2 suite from regular macOS Terminal. Treat this signature as a GUI launch failure before assertions and avoid relaunching browsers or Qt in the same sandbox.

On an affected Codex session, request command-scoped out-of-sandbox execution through the built-in approval mechanism before launching Playwright or other native GUI processes. The Playwright config stops when the macOS runner has `CODEX_SANDBOX=seatbelt`. With approval policy `never` or when escalation is unavailable, use regular macOS Terminal and record the observed test outcome. Keep Chromium’s sandbox and macOS security protections enabled. [Codex sandbox documentation](https://learn.chatgpt.com/docs/sandboxing)
