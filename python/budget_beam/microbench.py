"""Microbenchmark: microseconds per distance computation, single thread.

    ./.venv/bin/python -m budget_beam.microbench configs/smoke.yaml [--queries 1000] [--reps 3]

For each target, fixed ef runs at its list size calibrated on half A, and
beside it, in the same rotated passes (`timing.time_runs`):
  - `staged`: the checkpoint grid up to that list size, no policy and no
    features. By the order property it does exactly fixed ef's work, so its
    extra time per distance is the cost of staged bookkeeping alone.
  - `budget_beam`: at its own calibrated knob (its work differs).
  - every library reference of the graph kind at fixed ef's list size.

A guide while tuning the kernel, not a result: it prints and never writes a
record. Queries come from half B, as in `timed`. hnswlib counts no distances;
it searches our graph at the same list size, so its row uses fixed ef's count
(marked *). Faiss counts its own.
"""
from __future__ import annotations

import argparse


from . import _core
from .calibrate import calibrate
from .experiments.setup import load_config, open_workspace
from .records import code_state
from .timing import KernelRun, ReferenceRun, time_runs


def staged_schedule(grid, list_size: int) -> list[int]:
    """The grid's checkpoints below `list_size`, then `list_size` itself."""
    return [g for g in grid if g < list_size] + [list_size]


def bench(ws, target: float, n_queries: int, reps: int) -> list[tuple]:
    cfg = ws.config
    picked = ws.half_b[:n_queries]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_a = ws.test.subset(ws.half_a)
    specs = ws.specs()
    ef = int(calibrate(specs["fixed"], traces_a, target).knob)
    runs = {"fixed": KernelRun([ef]),
            "staged": KernelRun(staged_schedule(cfg.grid, ef))}
    if "budget_beam" in specs:
        spec = specs["budget_beam"]
        knob = calibrate(spec, traces_a, target).knob
        runs["budget_beam"] = KernelRun(spec.schedule(knob), spec.build(knob))
    runs.update({ref.name: ReferenceRun(ref, ef) for ref in ws.references()})
    timed = time_runs(ws.graph, queries, kth, runs, cfg.k, reps)
    fixed_dist = float(timed["fixed"]["ndist"].mean())
    rows = []
    for name, r in timed.items():
        if "ndist" in r:
            dist, own = float(r["ndist"].mean()), True
        elif r.get("dist_mean") is not None:
            dist, own = float(r["dist_mean"]), True
        else:
            dist, own = fixed_dist, False
        rows.append((target, name, ef, float(r["recall"].mean()), dist, own,
                     r["svc_s"] * 1e6, r["svc_s"] * 1e6 / dist))
    return rows


HEADER = ("target", "run", "ef", "recall", "dist/query", "us/query", "us/dist", "vs fixed")
NOTE = ("us/dist: mean service time / mean distances; * = fixed ef's count "
        "(hnswlib searches the same graph at the same list size)")


def _line(cells) -> str:
    return "  ".join(f"{c:>20}" if i == 1 else f"{c:>12}" for i, c in enumerate(cells))


def format_rows(rows: list[tuple]) -> list[str]:
    """One line per run; "vs fixed" is each run's us/dist over fixed ef's."""
    per_dist_fixed = rows[0][-1]
    return [_line((f"{t:.2f}", name, str(ef), f"{recall:.4f}",
                   f"{dist:.0f}" + ("" if own else "*"), f"{us:.1f}", f"{per:.4f}",
                   f"{per / per_dist_fixed:.3f}"))
            for t, name, ef, recall, dist, own, us, per in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--targets", type=float, nargs="+", default=None)
    args = parser.parse_args()

    state = code_state()
    ws = open_workspace(load_config(args.config))
    print(f"commit {state['git_sha']}{' (dirty)' if state['git_dirty'] else ''}, "
          f"{ws.config.name}, {args.queries} queries, {args.reps} passes, single thread, "
          f"{_core.L2_KERNEL} distances")
    print(_line(HEADER))
    for target in args.targets or ws.config.targets:
        print("\n".join(format_rows(bench(ws, target, args.queries, args.reps))))
    print(NOTE)


if __name__ == "__main__":
    main()
