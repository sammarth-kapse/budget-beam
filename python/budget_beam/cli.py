"""Command line entry point.

    python -m budget_beam.cli configs/smoke.yaml --steps offline timed loaded
"""
from __future__ import annotations

import argparse

from .experiments.loaded import run_loaded
from .experiments.model_size import run_model_size
from .experiments.offline import run_offline
from .experiments.setup import load_config, open_workspace
from .experiments.timed import run_timed

STEPS = {"offline": run_offline, "timed": run_timed, "loaded": run_loaded,
         "model_size": run_model_size}
COLUMNS = {
    "offline": ("target", "policy", "recall_mean", "recall_p5", "dist_mean",
                "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "matched"),
    "timed": ("target", "policy", "recall_mean", "svc_ms_mean", "svc_ms_p99",
              "checks_mean", "time_speedup_vs_fixed", "live_matches_replay"),
    "model_size": ("target", "trees", "leaves", "call_us", "recall_mean", "checks_mean",
                   "dist_speedup_vs_fixed", "time_speedup_vs_fixed"),
    "loaded": ("load", "policy", "recall_mean", "latency_ms_mean", "latency_ms_p99"),
}


def _cell(value) -> str:
    if isinstance(value, (tuple, list)):  # (ratio, low, high)
        return f"{value[0]:.2f}x [{value[1]:.2f}, {value[2]:.2f}]"
    if isinstance(value, float):
        return f"{value:.4g}"
    return "" if value is None else str(value)


def print_table(step: str, records: list[dict]) -> None:
    cols = COLUMNS[step]
    rows = [[_cell(r.get(c)) for c in cols] for r in records]
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(cols)]
    print(f"\n== {step} ==")
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Budget Beam experiments")
    parser.add_argument("config", help="path to an experiment YAML file")
    parser.add_argument("--steps", nargs="+", default=["offline"], choices=list(STEPS))
    args = parser.parse_args()

    workspace = open_workspace(load_config(args.config))
    for step in args.steps:
        print_table(step, STEPS[step](workspace))


if __name__ == "__main__":
    main()
