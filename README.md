# Budget Beam

**Early stopping for graph vector search with one shared threshold.**
CS 839 (Next-gen data systems), University of Wisconsin–Madison, Fall 2026.
Sammarth Kapse, Saksham Garg and Jeevesh Mahajan.

A graph index such as HNSW gives every query the same list size (`ef`), chosen so that the
*average* query meets a recall target. Most queries need far less search, and a few need more.
Budget Beam pauses each search at a series of list sizes, predicts how much recall more search
would add, and continues only while that gain per extra distance computation is worth one
threshold `λ` shared by all queries.

---

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [How it works](#how-it-works)
3. [Repository layout](#repository-layout)
4. [Getting started](#getting-started)
5. [Running experiments](#running-experiments)
6. [Datasets](#datasets)
7. [Rebuilding the figures and tables](#rebuilding-the-figures-and-tables)
8. [Demo app](#demo-app)
9. [Further documentation](#further-documentation)

---

## Results at a glance

All comparisons are at **exactly equal mean recall**, `k = 10`, with the model's cost included.

| Comparison | Result |
| --- | --- |
| Against the fastest plain search, recall 0.95 and 0.97 | **1.12× to 1.57× faster**, on three graph types (HNSW, NSG, Vamana) on MS MARCO and on GIST1M |
| Against the best default stopping rule | Faster in **14 of 21** combinations of dataset, graph and recall target, slower in none |
| Against LAET-style one-shot prediction, tuned per target | As fast as Budget Beam in most combinations |
| Against an oracle that knows each query's true recall | Captures about **half** of the oracle's saving on MS MARCO |
| Recall 0.98 to 0.99, or `k = 100` | Small gain |

The full evaluation, including disk, load and unseen-query results, is in the project report.

---

## How it works

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, Segoe UI, Helvetica, Arial, sans-serif','fontSize':'14px','lineColor':'#8c959f','edgeLabelBackground':'#eaeef2','primaryTextColor':'#1f2328'},'flowchart':{'curve':'basis','nodeSpacing':36,'rankSpacing':42,'padding':14}}}%%
flowchart LR
    Q([Query]):::io --> S(Search to the<br/>next checkpoint):::step
    S --> F(Read 21<br/>features):::step
    F --> M(Predict recall gain<br/>per extra distance):::model
    M --> D{Gain ≥ λ ?}:::decision
    D -->|yes · resume| S
    D -->|no| R([Return top k]):::io
    classDef io fill:#24292f,stroke:#8c959f,color:#ffffff
    classDef step fill:#f6f8fa,stroke:#d0d7de,color:#1f2328
    classDef model fill:#fff1e6,stroke:#D55E00,color:#1f2328
    classDef decision fill:#D55E00,stroke:#D55E00,color:#ffffff
```

- **Checkpoints.** The search pauses at 19 list sizes, from `L = 16` up to `L = 1024`. It resumes
  exactly where it paused, so pausing repeats no work.
- **Features.** At each checkpoint the search reads 21 cheap features in four groups: progress,
  distances, how much the results changed, and the state of the candidate frontier.
- **Model.** A gradient-boosted tree model (30 trees of 15 leaves, 25 KB, about 0.15 µs per call)
  predicts the recall gain over the next 1, 2, 4 and 8 checkpoints. Training uses 20,000 queries
  searched once each to `L = 1024`.
- **One threshold.** The search continues while the best predicted gain per extra distance is at
  least `λ`. `λ` is set once per recall target on separate calibration queries.
- **Under load.** Raising `λ` as the queue grows makes every query search a little less, which
  sheds load on a busy server.

---

## Repository layout

| Path | What it holds |
| --- | --- |
| `cpp/` | Search core in C++17: resumable search, checkpoint features, tree model, stopping rules, timed runner, multi-threaded server, hnswlib build and export |
| `python/budget_beam/` | Everything offline: datasets, traces, training, calibration, experiments, CLI |
| `configs/` | One YAML file per experiment |
| `baselines/` | Driver and build files for the DARTH authors' code (DARTH, DARTH+ and their LAET port) |
| `results/` | JSON records written by the experiment steps; every number in the report comes from one |
| `report/` | Figures, tables, captions and `numbers.json`, rebuilt from `results/` |
| `scripts/` | Data preparation and one script per report figure or table (`scripts/figs/`) |
| `app/` | Web demo: overview, results, live search and load test |
| `demo/` | Data export and live search used by the app |
| `tests/` | Property and parity tests |
| `docs/` | Design notes, data setup, decisions and evaluation protocol |

---

## Getting started

Requirements: Python 3.10 or newer, a C++17 compiler and CMake. Run every command from the repository root.

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -e . -r requirements.txt
make build    # compiles the C++ core into python/budget_beam
make test
make smoke    # the whole pipeline on synthetic data, about a minute
```

---

## Running experiments

Datasets and caches live outside git. Point `BUDGET_BEAM_DATA` at their folder, then run a
config:

```bash
export BUDGET_BEAM_DATA=/path/to/data
PYTHONPATH=python ./.venv/bin/python -m budget_beam.cli configs/msmarco1m.yaml --steps offline timed loaded
```

| Step | What it does |
| --- | --- |
| `offline` | Counted work for every stopping rule |
| `timed` | Wall-clock time on the live search loop |
| `loaded` | Open-loop load on the multi-threaded server |
| `model_size` | Model-size ablation |

Each step prints a table and writes JSON records under `results/<experiment>/`.

Main configs:

| Config | Setting |
| --- | --- |
| `msmarco1m.yaml`, `msmarco1m_nsg.yaml`, `msmarco1m_vamana.yaml` | MS MARCO 1M (bge-small) on HNSW, NSG, Vamana |
| `gist1m.yaml` | GIST1M on HNSW |
| `msmarco1m_bgebase*.yaml` | Larger embedding (bge-base, 768-d) |
| `msmarco250k.yaml`, `msmarco500k.yaml` | Smaller corpora |
| `*_k1.yaml`, `*_k100.yaml` | Other result sizes |
| `msmarco1m_vamana_ssd.yaml` | Graph reads from SSD |

---

## Datasets

| Dataset | Vectors | Graphs |
| --- | --- | --- |
| MS MARCO passages, bge-small | 1M × 384 | HNSW, NSG, Vamana |
| MS MARCO passages, bge-base | 1M × 768 | HNSW, NSG, Vamana |
| MS MARCO subsets | 250K, 500K | HNSW |
| GIST1M | 1M × 960 | HNSW |

Each dataset's queries are split into 20,000 for training, 2,500 for calibration and 2,500 for
reporting, with separate unseen queries read once at the end. See [`docs/DATA.md`](docs/DATA.md)
for downloading and preparing each dataset.

---

## Rebuilding the figures and tables

```bash
make figs
```

This reads only committed records under `results/` and writes `report/figs/`, `report/tables/`
and `report/captions.md`. Every number in the report is listed in `report/numbers.json` with the
record and field it comes from. See [`report/README.md`](report/README.md).

---

## Demo app

The web demo shows the results and runs Budget Beam live on an MS MARCO query, beside fixed `ef`
set to the same mean recall.

```bash
./.venv/bin/python -m pip install -r app/requirements.txt
(cd app/web && npm ci && npm run build)
./.venv/bin/python -m app.server    # http://127.0.0.1:8770
```

See [`app/README.md`](app/README.md) for exports, options and development mode.

---

## Further documentation

| Document | Contents |
| --- | --- |
| [`docs/DESIGN.md`](docs/DESIGN.md) | System design |
| [`docs/EVAL.md`](docs/EVAL.md) | Evaluation protocol |
| [`docs/DATA.md`](docs/DATA.md) | Dataset setup |
| [`docs/BASELINES.md`](docs/BASELINES.md) | Baseline rules and the authors' code |
| [`docs/ABLATIONS.md`](docs/ABLATIONS.md) | Ablations |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Decisions made along the way |
| [`docs/SCOPE.md`](docs/SCOPE.md) | Claims and related work |
