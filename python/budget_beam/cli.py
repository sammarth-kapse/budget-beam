"""Command line entry point.

    python -m budget_beam.cli configs/smoke.yaml --steps offline timed pareto loaded
    python -m budget_beam.cli configs/smoke.yaml --steps disk   # after python -m budget_beam.ssd
"""
from __future__ import annotations

import argparse

from .experiments.disk import run_disk
from .experiments.loaded import run_loaded
from .experiments.model_size import run_model_size
from .experiments.offline import run_offline
from .experiments.ladders import BracketError
from .experiments.pareto import run_pareto
from .experiments.tail import run_jump, run_tail
from .experiments.setup import load_config, open_workspace
from .experiments.timed import run_timed
from .records import code_state

STEPS = {"offline": run_offline, "timed": run_timed, "loaded": run_loaded,
         "model_size": run_model_size, "tail": run_tail,
         "jump": run_jump, "pareto": run_pareto, "disk": run_disk}
COLUMNS = {
    "offline": ("target", "policy", "recall_mean", "below_80", "below_target", "dist_mean",
                "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "matched"),
    "timed": ("target", "policy", "recall_mean", "recall_gap_vs_fixed", "below_80",
              "below_target", "svc_ms_mean", "svc_ms_p99", "svc_ms_pass_spread", "checks_mean",
              "time_speedup_vs_fixed", "time_speedup_vs_fixed_per_pass", "live_matches_replay"),
    "pareto": ("target", "policy", "ms_at_target", "baseline", "time_speedup",
               "time_speedup_per_pass", "time_speedup_vs_fixed", "dist_at_target",
               "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "below_80_at_target",
               "bracket", "live_matches_replay"),
    "disk": ("target", "policy", "reads_at_target", "reads_speedup_vs_fixed", "cpu_ms_at_target",
             "disk_ms_at_target", "time_speedup_vs_fixed", "disk_speedup_vs_fixed",
             "disk_speedup_per_pass", "bracket", "live_matches_replay"),
    "model_size": ("target", "trees", "leaves", "call_us", "recall_mean", "checks_mean",
                   "dist_speedup_vs_fixed", "time_speedup_vs_fixed"),
    "tail": ("target", "variant", "recall_mean", "svc_ms_mean", "svc_ms_p99", "svc_ms_p999",
             "time_speedup_vs_fixed", "p99_vs_fixed", "live_matches_replay"),
    "jump": ("target", "variant", "recall_mean", "svc_ms_mean", "svc_ms_p99", "checks_mean",
             "time_speedup_vs_fixed", "live_matches_replay"),
    "loaded": ("load", "policy", "recall_mean", "recall_gap_vs_fixed", "service_ms_mean",
               "latency_ms_mean", "latency_ms_p99", "p99_spread"),
}


def _cell(column: str, value) -> str:
    if column == "bracket":  # recall points from the target to the nearest point below/above
        return "none" if value is None else f"{value['below'] * 100:.2f}/{value['above'] * 100:.2f}"
    if value is None:
        return ""
    if column.endswith("_per_pass"):  # the spread of one ratio over the passes
        return f"{min(value):.2f}-{max(value):.2f}"
    if isinstance(value, (tuple, list)):  # (ratio, low, high)
        return f"{value[0]:.2f}x [{value[1]:.2f}, {value[2]:.2f}]"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def format_table(step: str, records: list[dict]) -> str:
    cols = COLUMNS[step]
    rows = [[_cell(c, r.get(c)) for c in cols] for r in records]
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(cols)]
    lines = [f"== {step} ==", "  ".join(c.ljust(w) for c, w in zip(cols, widths))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in rows]
    if "bracket" in cols:
        lines.append("bracket: recall points from the target to the nearest curve point "
                     "below / above (at most 0.30 each)")
    return "\n".join(lines)


def _save_table(workspace, step: str, records: list[dict]) -> None:
    table = format_table(step, records)
    print("\n" + table)
    # Keep the latest table of each step next to its JSON records.
    folder = workspace.config.results_dir / step
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "table.txt").write_text(table + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Budget Beam experiments")
    parser.add_argument("config", help="path to an experiment YAML file")
    parser.add_argument("--steps", nargs="+", default=["offline"], choices=list(STEPS))
    args = parser.parse_args()

    state = code_state()  # warns once if the tree has uncommitted changes
    print(f"commit {state['git_sha']}{' (dirty)' if state['git_dirty'] else ''}")
    workspace = open_workspace(load_config(args.config))
    for step in args.steps:
        try:
            records = STEPS[step](workspace)
        except BracketError as err:
            if err.records:
                _save_table(workspace, step, err.records)
            raise SystemExit(f"{step} failed: {err}") from err
        _save_table(workspace, step, records)


if __name__ == "__main__":
    main()
