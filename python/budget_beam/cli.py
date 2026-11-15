"""Command line entry point.

    python -m budget_beam.cli configs/smoke.yaml --steps offline timed pareto loaded
    python -m budget_beam.cli configs/smoke.yaml --steps disk   # after python -m budget_beam.ssd
    python -m budget_beam.cli configs/smoke.yaml --steps cost   # cost of the method
"""
from __future__ import annotations

import argparse

import numpy as np

from .experiments.cost import run_cost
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
         "jump": run_jump, "pareto": run_pareto, "disk": run_disk, "cost": run_cost}
# Record kind -> the tables printed from records of that kind: (title, columns).
PCT = ("svc_ms_p50", "svc_ms_p95", "svc_ms_p99", "svc_ms_p999")
TABLES = {
    "offline": [("offline", (
        "target", "policy", "recall_mean", "recall_p1", "recall_p5", "recall_p10", "below_80",
        "below_target", "dist_mean", "expansions_mean", "model_calls_mean",
        "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "matched"))],
    "timed": [
        ("timed", ("target", "policy", "recall_mean", "recall_gap_vs_fixed", "below_80",
                   "below_target", "svc_ms_mean", "svc_ms_p99", "svc_ms_pass_spread",
                   "checks_mean", "time_speedup_vs_fixed", "time_speedup_vs_fixed_per_pass",
                   "live_matches_replay")),
        ("timed: recall and latency distribution",
         ("target", "policy", "recall_mean", "recall_p1", "recall_p5", "recall_p10",
          "svc_ms_mean") + PCT),
        ("timed: overhead (instrumented pass; times in us per query)",
         ("target", "policy", "checks_mean", "model_calls_mean", "instrumented_us_mean",
          "features_us_mean", "policy_us_mean", "features_share", "policy_share",
          "instrumented_matches_timed", "model_calls_match_replay"))],
    "pareto": [
        ("pareto", ("target", "policy", "ms_at_target", "baseline", "time_speedup",
                    "time_speedup_per_pass", "time_speedup_vs_fixed", "dist_at_target",
                    "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "bracket",
                    "live_matches_replay")),
        ("pareto: distribution at the target",
         ("target", "policy", "recall_p1_at_target", "recall_p5_at_target",
          "recall_p10_at_target", "below_80_at_target", "below_target_at_target",
          "model_calls_mean_at_target") + tuple(f"{c}_at_target" for c in PCT)),
        ("pareto: share of the oracle's saving (oracle priced in the same unit)",
         ("target", "policy", "dist_at_target", "oracle_share_dist", "exp_at_target",
          "oracle_share_exp"))],
    "pareto_vs_rule": [("pareto: Budget Beam vs the best other rule (paired)",
                        ("target", "cost", "rival", "ratio", "verdict"))],
    "pareto_tail": [("pareto: equal tail (matched to fixed ef's tail at the target)",
                     ("target", "matched_on", "level", "policy", "time_at_level",
                      "time_speedup_vs_fixed", "dist_speedup_vs_fixed",
                      "exp_speedup_vs_fixed"))],
    "disk": [("disk (modelled)", (
        "target", "policy", "reads_at_target", "reads_speedup_vs_fixed", "oracle_share_reads",
        "cpu_ms_at_target", "disk_ms_at_target", "time_speedup_vs_fixed",
        "disk_speedup_vs_fixed", "disk_speedup_per_pass", "bracket", "live_matches_replay"))],
    "disk_vs_rule": [("disk (modelled): Budget Beam vs the best other rule (paired)",
                      ("target", "cost", "rival", "ratio", "verdict"))],
    "model_size": [("model_size", ("target", "trees", "leaves", "call_us", "recall_mean",
                                   "checks_mean", "dist_speedup_vs_fixed",
                                   "time_speedup_vs_fixed"))],
    "tail": [("tail", ("target", "variant", "recall_mean", "svc_ms_mean", "svc_ms_p99",
                       "svc_ms_p999", "time_speedup_vs_fixed", "p99_vs_fixed",
                       "live_matches_replay"))],
    "jump": [("jump", ("target", "variant", "recall_mean", "svc_ms_mean", "svc_ms_p99",
                       "checks_mean", "time_speedup_vs_fixed", "live_matches_replay"))],
    "loaded": [("loaded", ("load", "policy", "recall_mean", "recall_gap_vs_fixed",
                           "service_ms_mean", "latency_ms_mean", "latency_ms_p99",
                           "p99_spread"))],
    "cost": [("cost of the method (wall clock, this machine)",
              ("item", "seconds", "needed_by", "reproduces_cache"))],
    "cost_model": [("cost: model size", ("model", "trees", "leaves", "nodes", "bytes"))],
    "cost_queries": [("cost: labelled queries", ("n_train_queries", "n_calibration_queries",
                                                 "n_reporting_queries"))],
}
NOTES = {
    "bracket": "bracket: recall points from the target to the nearest curve point below / "
               "above (at most 0.30 each); '(knob)': wider, but no knob of that policy gets "
               "closer; 'out of range': no knob reaches the target",
    "verdict": "verdict: ratio = the rival's cost / Budget Beam's; 'tie' when its 95% "
               "interval holds 1",
}


def _cell(column: str, record: dict) -> str:
    value = record.get(column)
    if column == "bracket":  # recall points from the target to the nearest point below/above
        if record.get("target_in_range") is False:
            return "out of range"
        if value is None:
            return "none"
        cell = f"{value['below'] * 100:.2f}/{value['above'] * 100:.2f}"
        return cell + " (knob)" if record.get("bracket_knob_limit") else cell
    if value is None:
        return ""
    if column.endswith("_per_pass"):  # the spread of one ratio over the passes
        finite = [v for v in value if np.isfinite(v)]
        return f"{min(finite):.2f}-{max(finite):.2f}" if finite else "n/a"
    if isinstance(value, (tuple, list)):  # (value, low, high): a ratio, or a share
        unit = "" if column.startswith("oracle_share") else "x"
        return f"{value[0]:.2f}{unit} [{value[1]:.2f}, {value[2]:.2f}]"
    if isinstance(value, float):
        return f"{value:.4g}" if np.isfinite(value) else "n/a"
    return str(value)


def _one_table(title: str, cols, records: list[dict]) -> list[str]:
    rows = [[_cell(c, r) for c in cols] for r in records]
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(cols)]
    lines = [f"== {title} ==", "  ".join(c.ljust(w) for c, w in zip(cols, widths))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in rows]
    lines += [note for column, note in NOTES.items() if column in cols]
    return lines


def format_table(step: str, records: list[dict]) -> str:
    """Every table for the records of one step, grouped by record kind."""
    kinds = list(dict.fromkeys(r.get("kind", step) for r in records)) or [step]
    blocks = []
    for kind in kinds:
        group = [r for r in records if r.get("kind", step) == kind]
        for title, cols in TABLES.get(kind, TABLES.get(step, [])):
            blocks.append("\n".join(_one_table(title, cols, group)))
    return "\n\n".join(blocks)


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
