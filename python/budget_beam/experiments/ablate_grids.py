"""Task E8: the grid rows' checkpoints, their traces, and the limits they must respect.

The ablate step traces training queries and half A only on a grid row's
checkpoints (half B never), cached apart under `$BUDGET_BEAM_DATA/<exp>/ablate/`.
Task T1d (`tuned_best`) traces half B on one such grid through `traced` and
`with_plain_lists`, into its own cache.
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


def grid_search(ws: Workspace, name: str) -> SearchConfig:
    grid, horizons = grids(ws.config.grid)[name]
    return SearchConfig(ws.config.k, grid, horizons)


def traced(ws: Workspace, search: SearchConfig, path, queries, kth) -> Traces:
    """Traces of `queries` on `search`'s checkpoints, collected once and cached at `path`."""
    if path.exists():
        return Traces.load(path)
    out = collect(ws.graph, queries, kth, search, ws.config.threads)
    out.save(path)
    return out


def with_plain_lists(traces: Traces, plain: Traces, search: SearchConfig, where) -> Traces:
    """`traces` with the list curves of the default traces of the same queries
    (`plain`), checked: a staged search paused at L has done exactly a plain
    search's work at L."""
    traces.list_recall, traces.list_work = plain.list_recall, plain.list_work
    lists = np.asarray(search.grid)
    if len(traces) != len(plain) or traces.recall.shape[1] != len(lists) or \
            not np.array_equal(traces.work[:, :, 0], plain.list_work[:, lists, 0]):
        raise ValueError(f"{where} holds traces that do not match the grid {list(search.grid)}")
    return traces


def grid_traces(ws: Workspace, name: str) -> tuple[Traces, Traces, SearchConfig]:
    """(train, half A) traces on a grid row's checkpoints, collected once and cached
    apart; half B is not traced here."""
    search = grid_search(ws, name)
    train = traced(ws, search, grid_folder(ws) / f"traces_{name}_train.npz",
                   ws.bundle.queries("train"), ws.bundle.kth("train"))
    half_a = traced(ws, search, grid_folder(ws) / f"traces_{name}_half_a.npz",
                    ws.bundle.test[ws.half_a], ws.bundle.kth_test[ws.half_a])
    if train.recall.shape[1] != len(search.grid):
        raise ValueError(f"{grid_folder(ws)} holds {name} traces that do not match its grid")
    return train, with_plain_lists(half_a, ws.test.subset(ws.half_a), search,
                                   f"{grid_folder(ws)} ({name})"), search
