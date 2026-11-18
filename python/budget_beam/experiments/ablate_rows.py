"""Task E8: the rows of the `ablate` step, each v1 with one thing changed.

Every row's stops come from scores the C++ policies produce. A feature row
changes the feature arrays the forest is fitted on and that are handed to the
C++ policy for scoring; `FeatureExtractor` is untouched. A recall-floor row
thresholds two score arrays (v1's and the recall model's) and combines them.
Half B is never read: test traces are half A's, and the grid rows trace only
the training queries and half A, cached apart under `ablate/`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .. import _core
from .. import diagnosis as dg
from ..config import SearchConfig
from ..evaluate import Curve
from ..model import Models
from ..model.gbdt import FlatForest, _has_lightgbm, fit_forest
from ..model.train import needed_log2_list, train_gain
from ..policies import BudgetBeam, OneShot
from ..traces import Traces
from . import ablate_rival as RV
from .ablate_bounds import BOUND_TEXT, BOUNDS, PRICE_A, bound_row, price_row
from .ablate_floor import floor_row
from .ablate_grids import check_search, grid_traces
from .setup import Workspace
from .variants import Row, _policy_row

GROUPS = {
    "progress": ("stage", "log2_list", "log_ndist", "log_nexp"),
    "distance": ("d1", "dk", "dk_minus_d1", "dk_over_d1", "d_mid", "first_mean", "first_min",
                 "dk_over_first_dk"),
    "change": ("dk_drop", "d1_drop", "overlap_prev", "stable", "overlap_first", "since_change",
               "stage_inserts"),
    "frontier": ("frontier_close", "worst_over_dk"),
}
HORIZONS = {"h1": (1,), "h12": (1, 2), "h124": (1, 2, 4), "h8": (8,)}
FEATURES = ("no_distance", "no_change", "no_frontier", "no_progress", "only_progress",
            "frozen_first")
TRAIN_SIZES = (500, 1000, 2000, 5000, 10000)
TRAIN_ORDER_SEED = 0
MODELS = {"m10x7": (10, 7), "m30x7": (30, 7), "m60x15": (60, 15)}
FLOORS = {"floor50": 0.5, "floor70": 0.7, "floor90": 0.9}
SEEDS = (1, 2, 3, 4)
CAP = 256


@dataclass(frozen=True)
class Ablation:
    name: str
    family: str
    changed: str
    kind: str = "budget_beam"       # budget_beam | one_shot | floor | bound | price
    horizons: tuple | None = None   # None: the default
    grid: str = "default"           # a key of grids(), or the default grid
    features: str | None = None     # a name in FEATURES
    train_n: int | None = None      # fit on the first n of a fixed permutation
    trees_leaves: tuple | None = None
    seed: int = 0                   # gain: table subsample and forest; need: forest
    max_list: int | None = None     # one_shot only
    floor: float | None = None
    bound: str | None = None        # bound rows: "exact" or "done"
    price_a: float | None = None    # price rows: a in exp(a * (n - m))
    label: str | None = None        # rival rows: a key of ablate_rival.LABELS
    quantile: float | None = None   # rival rows: the need model's quantile loss
    boot: int | None = None         # rival rows: bootstrap resample seed

    @property
    def cached_model(self) -> bool:
        """Whether this row is v1's or one_shot's own cached model, unchanged."""
        return (self.horizons is None and self.grid == "default" and self.features is None
                and self.train_n is None and self.trees_leaves is None and self.seed == 0
                and self.label is None and self.quantile is None and self.boot is None)


def ablations() -> list[Ablation]:
    """Every row in order: v1 and one_shot first, then each family."""
    A = Ablation
    rows = [A("v1", "baseline", "nothing (the default Budget Beam)"),
            A("one_shot", "baseline", "nothing (the default one_shot)", kind="one_shot")]
    rows += [A(n, "horizons", f"horizons {h}", horizons=h) for n, h in HORIZONS.items()]
    rows += [A(n, "features", _feature_change(n), features=n) for n in FEATURES]
    rows += [A(f"n{n}", "training_size", f"gain model on {n} training queries", train_n=n)
             for n in TRAIN_SIZES]
    rows += [A(f"one_shot_n{n}", "training_size", f"need model on {n} training queries",
               kind="one_shot", train_n=n) for n in TRAIN_SIZES]
    rows += [A(n, "model_size", f"gain model {t} trees x {leaves} leaves", trees_leaves=(t, leaves))
             for n, (t, leaves) in MODELS.items()]
    rows += [A(n, "grid", f"{n} checkpoint grid, its own horizons, traces and gain model",
               grid=n) for n in ("coarse", "fine")]
    rows += [A(n, "recall_floor", f"stop only where v1 stops and predicted recall >= {f}",
               kind="floor", floor=f) for n, f in FLOORS.items()]
    rows += [A(f"seed{s}", "seeds", f"gain model seed {s}", seed=s) for s in SEEDS]
    rows += [A("one_shot_cap256", "seeds", "one_shot with max_list 256, seed 0",
               kind="one_shot", max_list=CAP)]
    rows += [A(f"one_shot_seed{s}", "seeds", f"need model seed {s}", kind="one_shot", seed=s)
             for s in SEEDS]
    rows += [A(f"one_shot_cap256_seed{s}", "seeds", f"need model seed {s}, max_list 256",
               kind="one_shot", seed=s, max_list=CAP) for s in SEEDS]
    rows += [A(n, "bound", f"bound (sees the future): v1, but a query also stops at the "
               f"first checkpoint where {BOUND_TEXT[b]}", kind="bound", bound=b)
             for n, b in BOUNDS.items()]
    rows += [A(n, "price", f"v1's price times exp({a:+g} * (need - training median)), the "
               "need model's prediction at the first checkpoint; no refit", kind="price",
               price_a=a) for n, a in PRICE_A.items()]
    return rows + rival_rows()


def rival_rows() -> list[Ablation]:
    """Task R1: one_shot with one thing changed, and v1 and one_shot on resamples."""
    A, f = Ablation, RV.FAMILY
    rows = [A(n, f, f"one_shot, need model label: {text}", kind="one_shot", label=n)
            for n, text in RV.LABELS.items()]
    rows += [A(n, f, f"one_shot, need model fitted with quantile loss at {q}",
               kind="one_shot", quantile=q) for n, q in RV.QUANTILES.items()]
    rows += [A(n, f, f"one_shot, need model {t} trees x {leaves} leaves", kind="one_shot",
               trees_leaves=(t, leaves)) for n, (t, leaves) in RV.SIZES.items()]
    rows += [A(n, f, f"one_shot predicting once at L = {L}: checkpoints the default grid "
               f"from {L} on, retraced, list sizes {L} to the last", kind="one_shot", grid=n)
             for n, L in RV.AT.items()]
    rows += [A(RV.boot_name(i), f, f"v1's gain model on bootstrap resample {i} of the "
               "training queries", boot=i) for i in RV.BOOTS]
    rows += [A(RV.one_shot_boot_name(i), f, f"one_shot's need model on bootstrap resample "
               f"{i} of the training queries", kind="one_shot", boot=i) for i in RV.BOOTS]
    return rows



def _feature_change(name: str) -> str:
    if name == "only_progress":
        return "every feature outside the progress group set to 0"
    if name == "frozen_first":
        return "features outside the progress group held at their first-checkpoint value"
    return f"the {name[3:]} group set to 0"


def feature_groups() -> dict[str, list[int]]:
    """Group -> feature columns; every C++ feature must be in exactly one group."""
    names = list(_core.feature_names())
    listed = [f for group in GROUPS.values() for f in group]
    missing = sorted(set(names) - set(listed))
    unknown = sorted(set(listed) - set(names))
    if missing or unknown or len(listed) != len(set(listed)):
        raise ValueError(f"feature groups do not match bb/features.h: in no group {missing}, "
                         f"not a feature {unknown}, or listed twice")
    return {g: [names.index(f) for f in group] for g, group in GROUPS.items()}


def ablated_feats(feats: np.ndarray, name: str) -> np.ndarray:
    """A copy of (n, S, F) features as the feature row `name` sees them."""
    cols = feature_groups()
    out = np.array(feats, np.float32, copy=True)
    if name == "frozen_first":
        frozen = [c for g, idx in cols.items() if g != "progress" for c in idx]
        out[:, :, frozen] = out[:, :1, frozen]
    elif name == "only_progress":
        out[:, :, [c for g, idx in cols.items() if g != "progress" for c in idx]] = 0
    else:
        out[:, :, cols[name[3:]]] = 0
    return out


@dataclass
class Context:
    """What the rows share: half-A traces, training traces and grid traces."""
    ws: Workspace
    traces_a: Traces
    sets: dict = field(default_factory=dict)   # grid -> (train, half A, search); oracles

    def on_grid(self, grid: str) -> tuple[Traces, Traces, SearchConfig]:
        if grid not in self.sets:
            self.sets[grid] = ((self.ws.train, self.traces_a, self.ws.config.search)
                               if grid == "default" else grid_traces(self.ws, grid))
        return self.sets[grid]

    def oracle_sweep(self, grid: str) -> dg.Sweep:
        key = ("oracle", grid)
        if key not in self.sets:
            self.sets[key] = dg.sweep_oracle(self.on_grid(grid)[1])
        return self.sets[key]

    def oracle(self, grid: str) -> Curve:
        _, traces, _ = self.on_grid(grid)
        o = self.oracle_sweep(grid)
        rows = np.arange(len(traces))
        return Curve(traces.recall[rows, o.stop], {"ndist": traces.ndist[rows, o.stop]})


def train_part(train: Traces, n: int | None) -> Traces:
    if n is None:
        return train
    if n > len(train):
        raise ValueError(f"a training-size row asks for {n} of {len(train)} training queries")
    perm = np.random.default_rng(TRAIN_ORDER_SEED).permutation(len(train))
    return train.subset(perm[:n])


def gbdt_params(ws: Workspace, a: Ablation) -> dict:
    params = dict(ws.config.model)
    if a.trees_leaves is not None:
        params.update(n_estimators=a.trees_leaves[0], num_leaves=a.trees_leaves[1])
    if a.seed:
        params["seed"] = a.seed
    if a.quantile is not None:
        params.update(loss="quantile", quantile=a.quantile)
    return params


def backend(ws: Workspace) -> str:
    if ws.config.backend != "auto":
        return ws.config.backend
    return "lightgbm" if _has_lightgbm() else "sklearn"


def same_forest(a: FlatForest, b: FlatForest) -> bool:
    """Whether two flattened forests are the same model (a seed that changed nothing:
    scikit-learn's random_state only draws the binning sample above 200,000 rows)."""
    return all(np.array_equal(getattr(a, f), getattr(b, f)) for f in
               ("feature", "threshold", "left", "right", "value", "roots")) and a.base == b.base


def need_model(ws: Workspace, train: Traces, grid, params: dict):
    return fit_forest(train.feats[:, 0], needed_log2_list(train, grid), ws.config.backend,
                      **params)


def build_row(ctx: Context, a: Ablation) -> Row:
    ws = ctx.ws
    train, traces, search = ctx.on_grid(a.grid)
    if a.horizons is not None:
        search = dataclasses.replace(search, horizons=a.horizons)
    check_search(search, traces, traces.list_recall.shape[1] - 1)
    params = gbdt_params(ws, a)
    facts = {"gbdt": params, "gbdt_backend": backend(ws), "grid": list(search.grid),
             "horizons": list(search.horizons), "needs_retrace": a.grid != "default",
             "train_order_seed": TRAIN_ORDER_SEED if a.train_n else None,
             "features_changed": a.features}
    if a.features is not None:
        train = dataclasses.replace(train, feats=ablated_feats(train.feats, a.features))
        traces = dataclasses.replace(traces, feats=ablated_feats(traces.feats, a.features))
        facts["features_set_to_first"] = a.features == "frozen_first"
    train = train_part(train, a.train_n)
    if a.boot is not None:
        train, boot_facts = RV.boot_part(train, a.boot)
        facts.update(boot_facts)
    if a.kind == "floor":
        return floor_row(a, search, ws.models, traces, facts)
    if a.kind == "bound":
        return bound_row(a, search, ws.models, traces, facts)
    if a.kind == "price":
        return price_row(a, search, ws.models, train, traces, facts)
    if a.kind == "one_shot":
        if a.family == RV.FAMILY:
            need, label_facts = RV.fit_need(ws.config.backend, train, search.grid, a.label,
                                            params)
            facts.update(label_facts)
        else:
            need = ws.models.need if a.cached_model else need_model(ws, train, search.grid,
                                                                    params)
        spec = OneShot(search, Models(ws.models.gain, ws.models.recall, need,
                                      ws.models.work_mult), max_list=a.max_list)
        facts.update(fit_queries=len(train), need_nodes=need.n_nodes,
                     max_list=spec.max_list, cached_model=a.cached_model)
        if a.seed:
            facts["same_forest_as_seed0"] = same_forest(need, ws.models.need)
        return _policy_row(a.name, spec, spec.ladder_knobs(), traces, a.grid, facts)
    if a.cached_model:
        models = ws.models
        facts.update(fit_queries=len(train), gain_rows=None)
    else:
        forest, mult, fit = train_gain(train, search, ws.config.backend, ws.config.cost,
                                       table_seed=a.seed, **params)
        models = Models(forest, ws.models.recall, ws.models.need, mult)
        facts.update(fit)
        if a.seed:
            facts["same_forest_as_seed0"] = same_forest(forest, ws.models.gain)
        if mult.shape != (search.n_stages, len(search.horizons)):
            raise ValueError(f"{a.name}: work multipliers {mult.shape} do not match the grid")
    spec = BudgetBeam(search, models)
    facts.update(gain_nodes=models.gain.n_nodes, cached_model=a.cached_model)
    return _policy_row(a.name, spec, spec.ladder_knobs(), traces, a.grid, facts)
