"""Task V3: two labelled, tuned variants of Budget Beam, and the rival under each change.

  grid10           E4 of docs/V2.md: checkpoints from L = 10, every 2 up to 32, then the
                   default grid; its own gain model, fitted on grid-10 traces of the
                   training queries (as the variants step fits `e4`)
  one_shot_grid10  one_shot on that grid: its prediction at L = 10, from a need model
                   fitted on the same traces
  cap256           v1 (the default grid and model) with every search stopped at L = 256
                   at the latest (`budget_beam: {max_list: 256}`, DECISIONS 14)
  one_shot_cap256  one_shot with v1's need model, choosing list sizes up to 256 only

Each tuned row runs beside every default row (`default_rows`) on the default graph;
nothing is rebuilt and no default cache is written. The grid-10 traces of all test
queries and the two grid-10 models live in `$BUDGET_BEAM_DATA/<experiment>/tuned/`; the
grid-10 training traces are the variants step's (`variants/traces_grid10_train.npz`).
"""
from __future__ import annotations

import numpy as np

from ..config import data_dir
from ..model import Models
from ..policies import BudgetBeam, OneShot
from ..traces import Traces, collect
from .setup import Workspace
from .variants import Variant, grid10_folder, grid10_search, grid10_split, need_model, \
    variant_models

CAP = 256
# tuned row -> (the default row it changes, the change)
TUNED = {"grid10": ("budget_beam", "grid10"), "one_shot_grid10": ("one_shot", "grid10"),
         "cap256": ("budget_beam", "cap256"), "one_shot_cap256": ("one_shot", "cap256")}
BUDGET_BEAM_ROWS = ("budget_beam", "grid10", "cap256")
GRID10_ORACLES = "_grid10"  # suffix of the oracle rows on E4's grid
CAP_ROW = "one_shot_cap"  # one_shot_cap<L>: one_shot with list sizes up to L
BEST_ROW = "one_shot_best_"  # one_shot_best_<row>_cap<L>: T2b, R1 of Nov 17


def label(name: str) -> dict:
    """Record fields that mark a row as tuned (a variant) or as a default row."""
    if name in TUNED:
        default, change = TUNED[name]
        return {"label": "tuned", "tuned": True, "variant_of": default, "change": change}
    if name.endswith(GRID10_ORACLES):
        return {"label": "tuned", "tuned": True, "variant_of": name[: -len(GRID10_ORACLES)],
                "change": "grid10"}
    if name.startswith(CAP_ROW) and name[len(CAP_ROW):].isdigit():  # tuned_caps_timed's rows
        return {"label": "tuned", "tuned": True, "variant_of": "one_shot",
                "change": name[len("one_shot_"):]}
    if name.startswith(BEST_ROW):  # tuned_caps_timed --best: one_shot_best_<row>_cap<L>
        return {"label": "tuned", "tuned": True, "variant_of": "one_shot",
                "change": name[len(BEST_ROW):]}
    return {"label": "default", "tuned": False}


def tuned_folder(ws: Workspace):
    return data_dir() / ws.config.name / "tuned"


def _same(a: Traces, b: Traces) -> bool:
    return all(np.array_equal(getattr(a, key), getattr(b, key))
               for key in ("feats", "ids", "dists", "work", "recall"))


def grid10_test(ws: Workspace) -> Traces:
    """Grid-10 traces of every test query, collected once and cached in tuned/.

    The list curves are the default ones (a plain search does not depend on the
    grid). Checked against them: a staged search paused at L has done exactly a
    plain search's work at L. Checked against the variants step's half-A traces
    when those exist: the same queries must give the same traces.
    """
    path = tuned_folder(ws) / "traces_grid10_test.npz"
    search = grid10_search(ws.config)
    if path.exists():
        test = Traces.load(path)
    else:
        test = collect(ws.graph, ws.bundle.test, ws.bundle.kth_test, search, ws.config.threads)
        test.save(path)
    test.list_recall, test.list_work = ws.test.list_recall, ws.test.list_work
    lists = np.asarray(search.grid)
    if test.recall.shape != (len(ws.bundle.test), len(lists)) or not np.array_equal(
            test.work[:, :, 0], ws.test.list_work[:, lists, 0]):
        raise ValueError(f"{path} does not match the E4 grid and the default list curves")
    half_a = grid10_folder(ws) / "traces_grid10_half_a.npz"
    if half_a.exists() and not _same(Traces.load(half_a), test.subset(ws.half_a)):
        raise ValueError(f"{path} differs from the variants step's {half_a} on half A")
    return test


def grid10_models(ws: Workspace) -> tuple[Models, dict]:
    """The gain model of `grid10` (the variants step's e4) and the need model of
    `one_shot_grid10`, both from grid-10 training traces only; cached in tuned/."""
    cfg = ws.config
    tag = "_".join([cfg.cost] + [f"{key}{value}" for key, value in sorted(cfg.model.items())])
    path = tuned_folder(ws) / f"models_grid10_{tag}.npz"
    if path.exists():
        models = Models.load(path)
    else:
        train = grid10_split(ws, "train", ws.bundle.queries("train"), ws.bundle.kth("train"))
        search = grid10_search(cfg)
        e4, _ = variant_models(ws, Variant.parse("e4"), train, search)
        need, _ = need_model(ws, train, search.grid, big=False)
        models = Models(gain=e4.gain, recall=ws.models.recall, need=need,
                        work_mult=e4.work_mult)
        models.save(path)
    return models, {"gain_nodes": models.gain.n_nodes, "need_nodes": models.need.n_nodes,
                    "models_cache": str(path)}


def one_shot_cap_row(ws: Workspace, cap: int) -> tuple[tuple, dict]:
    """one_shot with v1's need model choosing list sizes up to `cap`, on the default
    traces, and its facts (one_shot_cap256 here, one_shot_cap<L> in tuned_caps_timed)."""
    s = ws.config.search
    return (OneShot(s, ws.models, max_list=cap), ws.test), {"grid": list(s.grid),
                                                             "max_list": cap}


def default_rows(ws: Workspace) -> dict:
    """{name: (spec, test traces)} of every configured policy, as pareto runs them."""
    return {name: (spec, ws.test) for name, spec in ws.specs().items()}


def tuned_rows(ws: Workspace) -> tuple[dict, dict]:
    """The default rows followed by the four tuned rows, and facts about the
    tuned rows (grid, models) for their records."""
    cfg, s = ws.config, ws.config.search
    if CAP not in s.grid:
        raise ValueError(f"cap256 needs {CAP} on the checkpoint grid {s.grid}")
    rows = default_rows(ws)
    test10, (models10, facts10) = grid10_test(ws), grid10_models(ws)
    search10 = grid10_search(cfg)
    rows["grid10"] = (BudgetBeam(search10, models10, **cfg.budget_beam), test10)
    rows["one_shot_grid10"] = (OneShot(search10, models10), test10)
    rows["cap256"] = (BudgetBeam(s, ws.models, **{**cfg.budget_beam, "max_list": CAP}),
                      ws.test)
    rows["one_shot_cap256"], one_shot_cap_facts = one_shot_cap_row(ws, CAP)
    grid10_facts = {"grid": list(search10.grid), **facts10}
    facts = {"grid10": grid10_facts, "one_shot_grid10": grid10_facts,
             "cap256": {"grid": list(s.grid), "max_list": CAP},
             "one_shot_cap256": one_shot_cap_facts}
    return rows, facts
