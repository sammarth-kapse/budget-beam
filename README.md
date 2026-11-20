# Budget Beam

Stop a graph vector search when further work stops paying off.
CS 839 (Next-gen data systems), UW-Madison, Fall 2026.

A vector search server usually gives every query the same search effort (`ef`).
Most queries are easy and a few are hard. Budget Beam pauses each search at a
few checkpoints, predicts how much recall more searching would buy, and stops
when that gain is not worth one shared price of work (`lambda`). The price is
the same for every query, so effort flows to the queries where it helps most,
and one number trades recall against capacity for the whole server.

## Layout

| Path | What it holds |
| --- | --- |
| `cpp/` | Search core in C++17: resumable search, checkpoint features, tree model, policies, timed runner, multi-threaded server, hnswlib build and export |
| `python/budget_beam/` | Everything offline: datasets, traces, training, calibration, experiments, CLI |
| `configs/` | One YAML file per experiment |
| `tests/` | Property and parity tests (`make test`) |
| `docs/` | `SCOPE.md` (claims and related work), `DESIGN.md`, `DATA.md`, `DECISIONS.md` |
| `results/` | Result records written by the experiment steps |

## Quick start

Run commands from the repository root. Reuse the existing `.venv` when present.
For a new checkout only, create it with an explicitly chosen base Python
using `/path/to/python3.12 -m venv .venv`.

```bash
./.venv/bin/python -m pip install -e . -r requirements.txt
make build            # compiles the C++ core into python/budget_beam
make test
make smoke            # whole pipeline on synthetic data, about a minute
```

Run an experiment:

```bash
export BUDGET_BEAM_DATA=/path/to/data     # datasets and caches live outside git
PYTHONPATH=python ./.venv/bin/python -m budget_beam.cli configs/esci200k.yaml --steps offline timed loaded
```

Steps: `offline` (counted work, all policies), `timed` (wall clock on the live
loop), `loaded` (open-loop multi-threaded server), `model_size` (ablation).
Each step prints a table and writes JSON records under `results/<name>/`.

See `docs/DATA.md` for getting the ESCI and MS MARCO datasets in place.
See [the app guide](app/README.md) for backend startup, frontend development and browser tests.
