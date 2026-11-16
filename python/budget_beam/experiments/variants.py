"""Task V2a: five changes to Budget Beam, tested offline as named variants.

Half A only, nothing timed (docs/DECISIONS.md row 47). Every row is read at
exactly each target mean recall on half A, as in `diagnose`: distances there,
the speedup over fixed ef (every integer list size, from the list curves), the
share of the oracle's saving, the ratio to v1 (the default Budget Beam), and
model calls per query. Intervals are paired bootstraps over half-A queries.

  E1  one more horizon: the gain to the last checkpoint
  E2  a monotone map per checkpoint on the gain model, fitted on held-out
      training queries (`model/isotonic.py`); `e2_control` is the same forest
      without the map, so the map's effect is not confused with the smaller
      training set
  E3  distance features over the query's own scale (`bb::scale_free`)
  E4  checkpoints from L = 10, every 2 up to 32 (needs new traces, cached
      apart from the default ones)
  E5  a larger gain model (100 trees x 31 leaves)

Default caches and records are never written: new traces go to
`$BUDGET_BEAM_DATA/<experiment>/variants/`, records to
`results/<experiment>/variants/<row>/`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import diagnosis as dg
from ..config import SearchConfig, data_dir
from ..evaluate import Curve, Resamples, at_target, bracket, interval, reach_share, value_at
from ..model import Models
from ..model.gbdt import fit_forest
from ..model.train import needed_log2_list, train_gain
from ..policies import BudgetBeam, OneShot
from ..traces import Traces, collect
from .setup import Workspace
from .variant_checks import e2_calibration, scale_spread

TARGETS = (0.92, 0.95, 0.97, 0.98, 0.99)
HOLDOUT = 0.2  # share of training queries E2 keeps out of the forest for its map
BIG_MODEL = {"n_estimators": 100, "num_leaves": 31}
CODES = {"e1": "end_horizon", "e2": "calibrated", "e3": "scale_free", "e4": "grid10",
         "e5": "big"}
# Singles, then the combinations chosen from the singles on half A (docs/V2.md says why),
# then one_shot with v1's need model, on E4's grid, and at E5's model size.
ROWS = ("v1", "e1", "e2", "e2_control", "e3", "e4", "e5",
        "e1+e4", "e4+e5", "e3+e5", "e1+e3+e4+e5", "e1+e2+e3+e4+e5",
        "one_shot", "one_shot_e4", "one_shot_e5")
N_BOOT = 1000


@dataclass(frozen=True)
class Variant:
    name: str
    end_horizon: bool = False
    calibrated: bool = False
    holdout_only: bool = False
    scale_free: bool = False
    grid10: bool = False
    big: bool = False

    @classmethod
    def parse(cls, name: str) -> "Variant":
        """'v1', 'e2_control', or E codes joined by '+' (e.g. 'e1+e2')."""
        if name == "v1":
            return cls(name)
        if name == "e2_control":
            return cls(name, holdout_only=True)
        return cls(name, **{CODES[code]: True for code in name.split("+")})

    @property
    def needs_retrace(self) -> bool:
        return self.grid10


def grid10(k: int, grid) -> tuple:
    """E4: every 2 from k to 32, then the default grid above 32 (M3's lower part only)."""
    return tuple(range(k, 32, 2)) + (32,) + tuple(g for g in grid if g > 32)


def search_config(ws: Workspace, v: Variant) -> SearchConfig:
    cfg = ws.config
    grid = grid10(cfg.k, cfg.grid) if v.grid10 else tuple(cfg.grid)
    horizons = tuple(cfg.horizons) + ((len(grid) - 1,) if v.end_horizon else ())
    return SearchConfig(cfg.k, grid, horizons)


def grid10_search(cfg) -> SearchConfig:
    return SearchConfig(cfg.k, grid10(cfg.k, cfg.grid), tuple(cfg.horizons))


def grid10_folder(ws: Workspace):
    return data_dir() / ws.config.name / "variants"


def grid10_split(ws: Workspace, split: str, queries, kth) -> Traces:
    """Traces of one query set on E4's grid, collected once and cached apart."""
    path = grid10_folder(ws) / f"traces_grid10_{split}.npz"
    if path.exists():
        return Traces.load(path)
    traces = collect(ws.graph, queries, kth, grid10_search(ws.config), ws.config.threads)
    traces.save(path)
    return traces


def grid10_traces(ws: Workspace) -> tuple[Traces, Traces]:
    """(train, half A) traces on E4's grid, collected once and cached apart.

    Half B is not traced. Half A gets the default list curves (a plain search
    does not depend on the grid). A staged search paused at L has done exactly
    a plain search's work at L, which checks the cache against the grid.
    """
    cfg, folder = ws.config, grid10_folder(ws)
    search = grid10_search(cfg)
    out = {"train": grid10_split(ws, "train", ws.bundle.queries("train"),
                                 ws.bundle.kth("train")),
           "half_a": grid10_split(ws, "half_a", ws.bundle.test[ws.half_a],
                                  ws.bundle.kth_test[ws.half_a])}
    half_a, plain = out["half_a"], ws.test.subset(ws.half_a)
    half_a.list_recall, half_a.list_work = plain.list_recall, plain.list_work
    lists = np.asarray(search.grid)
    if half_a.recall.shape[1] != len(lists) or not np.array_equal(
            half_a.work[:, :, 0], plain.list_work[:, lists, 0]):
        raise ValueError(f"{folder} holds grid-10 traces that do not match the E4 grid")
    return out["train"], half_a


def variant_models(ws: Workspace, v: Variant, train: Traces, search: SearchConfig):
    """The gain model of a variant (from training traces only) and facts about it."""
    params = {**ws.config.model, **(BIG_MODEL if v.big else {})}
    forest, mult, facts = train_gain(
        train, search, ws.config.backend, ws.config.cost, scale_free=v.scale_free,
        holdout=HOLDOUT if (v.calibrated or v.holdout_only) else 0.0,
        calibrate=v.calibrated, **params)
    models = Models(gain=forest, recall=ws.models.recall, need=ws.models.need,
                    work_mult=mult, gain_scale_free=v.scale_free)
    return models, {**facts, "gbdt": params, "gain_nodes": forest.n_nodes}


def need_model(ws: Workspace, train: Traces, grid, big: bool):
    params = {**ws.config.model, **(BIG_MODEL if big else {})}
    return fit_forest(train.feats[:, 0], needed_log2_list(train, grid), ws.config.backend,
                      **params), params


def _on_grid10(name: str) -> bool:
    """one_shot_e4 is one_shot on E4's grid; one_shot_e5 has E5's model size."""
    if name.startswith("one_shot"):
        return name == "one_shot_e4"
    return Variant.parse(name).grid10


@dataclass
class Row:
    name: str
    curve: Curve
    calls: object        # knob index -> mean model calls on half A
    oracle: str          # key of the oracle on this row's grid
    facts: dict
    spec: object         # the policy spec (its models, grid and horizons)


def _policy_row(name, spec, knobs, traces, oracle, facts) -> Row:
    rows = np.arange(len(traces))
    if isinstance(spec, BudgetBeam):
        stop = np.stack([spec.stops(traces, knob) for knob in knobs])
        curve = Curve(traces.recall[rows, stop], {"ndist": traces.ndist[rows, stop]})
    else:
        outs = [spec.outcome(traces, knob) for knob in knobs]
        curve = Curve(np.stack([o.recall for o in outs]),
                      {"ndist": np.stack([o.ndist for o in outs])})
    calls = lambda i: float(spec.model_calls(traces, knobs[i]).mean())  # noqa: E731
    return Row(name, curve, calls, oracle, facts, spec)


def build_rows(ws: Workspace, names=None) -> tuple[dict, dict, Curve]:
    """Every row's curve on half A, the oracles (default and E4 grid), and fixed ef."""
    names = ROWS if names is None else names
    traces_a = ws.test.subset(ws.half_a)
    lists = np.arange(ws.config.k, ws.config.grid[-1] + 1)
    fixed = Curve(traces_a.list_recall[:, lists].T, {"ndist": traces_a.list_work[:, lists, 0].T
                                                    .astype(np.float64)})
    sets = {"default": (ws.train, traces_a)}
    if any(_on_grid10(name) for name in names):
        sets["grid10"] = grid10_traces(ws)
    oracles = {}
    for key, (_, traces) in sets.items():
        o = dg.sweep_oracle(traces)
        rows = np.arange(len(traces))
        oracles[key] = Curve(traces.recall[rows, o.stop], {"ndist": traces.ndist[rows, o.stop]})
    out = {}
    for name in names:
        key = "grid10" if _on_grid10(name) else "default"
        train, traces = sets[key]
        if name.startswith("one_shot"):
            search = (search_config(ws, Variant("e4", grid10=True)) if key == "grid10"
                      else ws.config.search)
            need, params = (ws.models.need, ws.config.model) if name == "one_shot" else \
                need_model(ws, train, search.grid, big=name == "one_shot_e5")
            models = Models(ws.models.gain, ws.models.recall, need, ws.models.work_mult)
            spec = OneShot(search, models)
            out[name] = _policy_row(name, spec, spec.ladder_knobs(), traces, key,
                                    {"gbdt": params, "need_nodes": need.n_nodes,
                                     "grid": list(search.grid)})
            continue
        v = Variant.parse(name)
        search = search_config(ws, v)
        models, facts = (ws.models, {"gbdt": ws.config.model,
                                     "gain_nodes": ws.models.gain.n_nodes}) \
            if name == "v1" else variant_models(ws, v, train, search)
        spec = BudgetBeam(search, models)
        facts.update(grid=list(search.grid), horizons=list(search.horizons),
                     needs_retrace=v.needs_retrace)
        out[name] = _policy_row(name, spec, spec.ladder_knobs(), traces, key, facts)
    return out, oracles, fixed


def _calls_at(row: Row, target: float) -> float | None:
    """Model calls per query at the target, linear between the two nearest points."""
    recall = row.curve.recall.mean(1).astype(np.float64)  # float64, as DECISIONS row 34
    below, above = np.flatnonzero(recall <= target), np.flatnonzero(recall >= target)
    if not len(below) or not len(above):
        return None
    i, j = below[np.argmax(recall[below])], above[np.argmin(recall[above])]
    return value_at(recall[[i, j]], [row.calls(i), row.calls(j)], target)


def _num(x) -> float | None:
    """A float, or None where it is undefined (a curve that misses the target)."""
    return float(x) if np.isfinite(x) else None


def run_variants(ws: Workspace) -> list[dict]:
    cfg = ws.config
    rows, oracles, fixed = build_rows(ws)
    rs = Resamples(len(ws.half_a), 1, N_BOOT)
    folder = cfg.results_dir / "variants"
    records = []
    for target in TARGETS:
        wf, wf_d = at_target(fixed, target, "ndist"), at_target(fixed, target, "ndist", rs)
        wo = {k: (at_target(c, target, "ndist"), at_target(c, target, "ndist", rs))
              for k, c in oracles.items()}
        v1, v1_d = at_target(rows["v1"].curve, target, "ndist"), \
            at_target(rows["v1"].curve, target, "ndist", rs)
        for row in rows.values():
            w, w_d = at_target(row.curve, target, "ndist"), at_target(row.curve, target, "ndist", rs)
            share = lambda o, o_d: interval((wf - w) / (wf - o), (wf_d - w_d) / (wf_d - o_d))  # noqa: E731
            reachable = bool(np.isfinite(w))
            record = dict(
                experiment=cfg.name, kind="variant", query_set="half_a",
                n_queries=len(ws.half_a), target=target, variant=row.name,
                reachable=reachable, target_in_range=reachable, dist_at_target=_num(w),
                dist_speedup_vs_fixed=interval(wf / w, wf_d / w_d),
                oracle_share_dist=share(*wo["default"]),
                vs_v1=interval(v1 / w, v1_d / w_d),
                model_calls_mean_at_target=_calls_at(row, target) if reachable else None,
                bracket=bracket(row.curve.recall.mean(1), target),
                draws_reaching_target=reach_share(row.curve, target, rs),
                recall_range=[float(row.curve.recall.mean(1).min()),
                              float(row.curve.recall.mean(1).max())],
                fixed_dist_at_target=_num(wf), oracle_dist_at_target=_num(wo["default"][0]),
                oracle_speedup_vs_fixed=_num(wf / wo["default"][0]), **row.facts)
            if row.oracle != "default":
                record.update(oracle_share_own_grid=share(*wo[row.oracle]),
                              oracle_own_grid_speedup_vs_fixed=_num(wf / wo[row.oracle][0]))
            ws.record(folder / row.name, f"{target}", **record)
            records.append(record)
    common = dict(experiment=cfg.name, kind="variant_check")
    checks = {"scale_spread": scale_spread(ws)}
    if "e2" in rows:
        checks["e2_calibration"] = e2_calibration(ws, rows["e2"].spec)
    for name, fields in checks.items():
        ws.record(folder / "checks", name, **common, check=name, **fields)
        records.append(dict(common, check=name, **fields))
    return records
