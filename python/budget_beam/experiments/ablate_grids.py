"""Task E8: the grid rows' checkpoints, their traces, and the limits they must respect.

Training queries and half A only are traced on a grid row's checkpoints (half B
is never traced), cached apart under `$BUDGET_BEAM_DATA/<exp>/ablate/`.
"""
from __future__ import annotations

import numpy as np

from ..config import DEFAULT_HORIZONS, SearchConfig, data_dir
from .ablate_rival import AT, at_grid
from ..traces import Traces, collect
from .setup import Workspace

COARSE = (16, 24, 40, 64, 96, 160, 256, 384, 640, 1024)


def fine_grid(grid) -> tuple:
    """The grid plus the rounded geometric mean of each pair of neighbouring sizes."""
    mids = [int(round(np.sqrt(a * b))) for a, b in zip(grid[:-1], grid[1:])]
    return tuple(sorted(set(grid) | set(mids)))


def grids(default) -> dict:
    """Grid rows: name -> (checkpoints, horizons). The at<L> grids are R1's one-shot
    rows (their horizons are the default's and only serve the limit check)."""
    out = {"coarse": (COARSE, (1, 2, 4)), "fine": (fine_grid(default), (2, 4, 8, 16))}
    out.update({name: (at_grid(tuple(default), start), DEFAULT_HORIZONS)
                for name, start in AT.items()})
    return out


def check_search(search: SearchConfig, traces: Traces, max_list: int) -> None:
    """No fixed limit on checkpoints or horizons is hit (nothing is clipped)."""
    grid, horizons = list(search.grid), list(search.horizons)
    problems = []
    if grid != sorted(set(grid)) or grid[0] < search.k or grid[-1] > max_list:
        problems.append(f"grid {grid} is not increasing within [k, {max_list}]")
    if horizons != sorted(set(horizons)) or horizons[0] < 1 or horizons[-1] > len(grid) - 1:
        problems.append(f"horizons {horizons} are not increasing within [1, {len(grid) - 1}]")
    if traces.recall.shape[1] != len(grid):
        problems.append(f"traces have {traces.recall.shape[1]} stages, the grid {len(grid)}")
    if problems:
        raise ValueError("; ".join(problems))


def grid_folder(ws: Workspace):
    return data_dir() / ws.config.name / "ablate"


def grid_traces(ws: Workspace, name: str) -> tuple[Traces, Traces, SearchConfig]:
    """(train, half A) traces on a grid row's checkpoints, collected once and cached
    apart; half B is not traced. Checked against the default list curves: a staged
    search paused at L has done exactly a plain search's work at L."""
    grid, horizons = grids(ws.config.grid)[name]
    search = SearchConfig(ws.config.k, grid, horizons)
    out = {}
    for split, queries, kth in (("train", ws.bundle.queries("train"), ws.bundle.kth("train")),
                                ("half_a", ws.bundle.test[ws.half_a],
                                 ws.bundle.kth_test[ws.half_a])):
        path = grid_folder(ws) / f"traces_{name}_{split}.npz"
        if path.exists():
            out[split] = Traces.load(path)
        else:
            out[split] = collect(ws.graph, queries, kth, search, ws.config.threads)
            out[split].save(path)
    half_a, plain = out["half_a"], ws.test.subset(ws.half_a)
    half_a.list_recall, half_a.list_work = plain.list_recall, plain.list_work
    lists = np.asarray(grid)
    if half_a.recall.shape[1] != len(lists) or out["train"].recall.shape[1] != len(lists) or \
            not np.array_equal(half_a.work[:, :, 0], plain.list_work[:, lists, 0]):
        raise ValueError(f"{grid_folder(ws)} holds {name} traces that do not match its grid")
    return out["train"], half_a, search
