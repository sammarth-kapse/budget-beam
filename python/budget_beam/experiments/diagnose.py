"""Task M0: where Budget Beam's gap to the oracle comes from, offline.

Reads cached traces and models only, on half A (`diagnosis.py` says why), and
writes records under `results/<experiment>/diagnosis/`:
- `rules_<target>_<rule>`: distances at exactly the target and the share of
  the oracle's saving over fixed ef, for every stopping rule and for Budget
  Beam's rule with the true gain, the query's own extra work, or both;
- `stops_<target>_<rule>`: queries each staged rule stops before, at or after
  the oracle's checkpoint, and the work each group loses;
- `calibration_*`, `work_*`: the gain model's predictions against the true
  gain by checkpoint and horizon, and the work estimate against each query's
  own work;
- `importance_<input>`: the gain model's split shares and permutation importance;
- `grid_<target>_<grid>`: the oracle on other checkpoint grids (task M3), from
  the list curves;
- `scale_<stages>`: whether M2's local-scale feature carries a signal the
  gain model lacks (rank correlation with the true gain among rows with the
  same prediction);
- `plateau`: recall that arrives only after more than the longest horizon of
  checkpoints with no change;
- `query_scale`: how much the queries' norms and exact k-th distances vary, which
  says whether raw distance features compare across queries.
"""
from __future__ import annotations

import numpy as np

from .. import _core
from .. import diagnosis as dg
from ..evaluate import cost_at
from .setup import Workspace

TARGETS = (0.92, 0.95, 0.97, 0.98, 0.99)
STAGED = ("budget_beam", "one_shot_staged", "recall_target", "patience")
# Budget Beam's rule with parts of the decision replaced by the truth.
VARIANTS = {"bb_own_work": (False, True), "bb_true_gain": (True, False),
            "bb_true_gain_own_work": (True, True)}
STAGE_GROUPS = ((0, 0), (1, 3), (4, 8), (9, 17))


def m3_grid(k: int) -> tuple:
    """Task M3's shape: finer below 32 (from k), coarser above 256."""
    return tuple(sorted({*range(k, 32, 2), 32, 40, 48, 64, 80, 96, 128, 160, 192, 256,
                         384, 512, 768, 1024}))


def _curve(spec, traces) -> tuple[np.ndarray, np.ndarray]:
    """Mean recall and distances of a policy at every ladder knob."""
    outs = [spec.outcome(traces, knob) for knob in spec.ladder_knobs()]
    return np.array([o.recall.mean() for o in outs]), np.array([o.ndist.mean() for o in outs])


def _staged_sweep(spec, traces) -> dg.Sweep:
    """A staged policy's own stops (the C++ policy's scores) at every ladder knob."""
    knobs, rows = spec.ladder_knobs(), np.arange(len(traces))
    stop = np.stack([spec.stops(traces, knob) for knob in knobs])
    return dg.Sweep(np.asarray(knobs, np.float64), traces.recall[rows, stop].mean(1),
                    traces.ndist[rows, stop].mean(1), stop)


def run_diagnose(ws: Workspace) -> list[dict]:
    cfg, specs = ws.config, ws.specs()
    folder = cfg.results_dir / "diagnose"
    traces = ws.test.subset(ws.half_a)
    horizons, grid = cfg.horizons, cfg.grid
    common = dict(experiment=cfg.name, query_set="half_a", n_queries=len(traces))
    records = []

    def record(name, kind, **fields):
        out = dict(kind=kind, **common, **fields)
        ws.record(folder, name, **out)
        records.append(out)

    mult = ws.models.work_mult
    x = dg.gain_inputs(traces, horizons, mult)
    pred, true = dg.predicted_gain(ws.models.gain, x), dg.true_gain(traces, horizons)
    pop, own = dg.expected_extra(traces, mult), dg.own_extra(traces, horizons)

    fixed_r, fixed_w = dg.fixed_curve(traces, cfg.k, grid[-1])
    oracle = dg.sweep_oracle(traces)
    sweeps = {name: _staged_sweep(specs[name], traces) for name in STAGED}
    for name, (use_true, use_own) in VARIANTS.items():
        sweeps[name] = dg.sweep_rule(traces, dg.scores(true if use_true else pred,
                                                       own if use_own else pop))
    curves = {"one_shot": _curve(specs["one_shot"], traces),
              **{name: (s.recall, s.ndist) for name, s in sweeps.items()}}

    for target in TARGETS:
        w_fixed, w_oracle = cost_at(fixed_r, fixed_w, target), oracle.at(target)
        for name, (recall, ndist) in {"fixed": (fixed_r, fixed_w),
                                      "oracle": (oracle.recall, oracle.ndist), **curves}.items():
            w = cost_at(recall, ndist, target)
            record(f"rules_{target}_{name}", "diagnosis_rules", target=target, rule=name,
                   dist_at_target=w, dist_speedup_vs_fixed=w_fixed / w,
                   oracle_share=dg.oracle_share(w_fixed, w, w_oracle),
                   recall_range=[float(np.min(recall)), float(np.max(recall))])
        o = oracle.first_reaching(target)
        if o is None:
            continue
        price, o_stop = float(oracle.prices[o]), oracle.stop[o]
        for name in STAGED + tuple(VARIANTS):
            i = sweeps[name].first_reaching(target)
            if i is None:
                continue
            stop = sweeps[name].stop[i]
            record(f"stops_{target}_{name}", "diagnosis_stops", target=target, rule=name,
                   knob=float(sweeps[name].prices[i]), oracle_price=price,
                   **dg.stop_groups(traces, stop, o_stop, price),
                   by_oracle_stop=dg.loss_by_oracle_stop(traces, stop, o_stop, price))

    true_gain_sweep = sweeps["bb_true_gain"]
    record("plateau", "diagnosis_plateau", **dg.plateaus(traces, max(horizons)),
           true_gain_recall_above_price_0=float(true_gain_sweep.recall[:-1].max()),
           true_gain_recall_at_price_0=float(true_gain_sweep.recall[-1]))
    norms = np.linalg.norm(ws.bundle.test[ws.half_a].astype(np.float64), axis=1)
    kth = ws.bundle.kth_test[ws.half_a].astype(np.float64)
    p10, p50, p90 = np.percentile(kth, [10, 50, 90])
    record("query_scale", "diagnosis_query_scale", query_norm_mean=float(norms.mean()),
           query_norm_cv=float(norms.std() / norms.mean()), kth_dist_p10=float(p10),
           kth_dist_p50=float(p50), kth_dist_p90=float(p90),
           kth_dist_p90_over_p10=float(p90 / p10))
    _calibration(ws, record, traces, pred, true, pop, own, x)
    _grids(ws, record, traces, fixed_r, fixed_w, curves["budget_beam"])
    _scale_signal(ws, record, traces, pred, true)
    return records


def _calibration(ws, record, traces, pred, true, pop, own, x) -> None:
    horizons, last = ws.config.horizons, traces.recall.shape[1] - 1
    for s in range(last):
        missing = traces.recall[:, s] < 1.0
        any_gain = true[:, s, -1] > 0
        record(f"calibration_stage_{s}", "diagnosis_calibration_stage", stage=s,
               list_size=int(ws.config.grid[s]), share_missing=float(missing.mean()),
               **dg.calibration(pred[:, s], true[:, s]),
               pred_mean_exact=float(pred[~missing, s].mean()) if (~missing).any() else None,
               pred_mean_missing=float(pred[missing, s].mean()) if missing.any() else None,
               auc_any_gain=dg.auc(pred[:, s].max(-1), any_gain))
        ratio = own[:, s] / pop[:, s]
        record(f"work_stage_{s}", "diagnosis_work", stage=s, list_size=int(ws.config.grid[s]),
               **{f"own_over_expected_h{h}_{name}": float(np.percentile(ratio[:, j], q))
                  for j, h in enumerate(horizons) if h in (1, 4)
                  for name, q in (("p10", 10), ("p50", 50), ("p90", 90))})
    for j, h in enumerate(horizons):
        record(f"calibration_horizon_{h}", "diagnosis_calibration_horizon", horizon=h,
               **dg.calibration(pred[:, :last, j], true[:, :last, j]))
    for b, row in enumerate(dg.binned_calibration(pred[:, :last], true[:, :last])):
        record(f"calibration_bin_{b}", "diagnosis_calibration_bin", bin=b, **row)
    names = list(_core.feature_names()) + ["log2_horizon", "log_work_mult"]
    flat_x = x[:, :last].reshape(-1, x.shape[-1])
    perm = dg.permutation_importance(ws.models.gain, flat_x, true[:, :last].ravel())
    split = dg.split_counts(ws.models.gain, len(names))
    for j, name in enumerate(names):
        record(f"importance_{name}", "diagnosis_importance", input=name,
               split_share=float(split[j]), permutation=float(perm[j]))


def _grids(ws, record, traces, fixed_r, fixed_w, bb_curve) -> None:
    k, grid = ws.config.k, ws.config.grid
    grids = {"current": grid, "m3": m3_grid(k), "every_list": tuple(range(k, grid[-1] + 1))}
    sweeps = {name: dg.grid_oracle(traces, g) for name, g in grids.items()}
    for target in TARGETS:
        w_fixed, w_bb = cost_at(fixed_r, fixed_w, target), cost_at(*bb_curve, target)
        w_now = sweeps["current"].at(target)
        for name, g in grids.items():
            w = sweeps[name].at(target)
            record(f"grid_{target}_{name}", "diagnosis_grid", target=target, grid=name,
                   n_stages=len(g), first_list=int(g[0]), oracle_dist_at_target=w,
                   oracle_vs_current_grid=w_now / w, oracle_speedup_vs_fixed=w_fixed / w,
                   bb_share_of_this_oracle=dg.oracle_share(w_fixed, w_bb, w))


def _scale_signal(ws, record, traces, pred, true) -> None:
    """M2: d1 and dk over the local scale of the nodes they belong to."""
    k = ws.config.k
    nodes = np.unique(np.r_[traces.ids[:, :, 0].ravel(), traces.ids[:, :, k - 1].ravel()])
    nodes = nodes[nodes >= 0]
    scale = dict(zip(nodes.tolist(), dg.node_scale(ws.graph.vectors, ws.graph.adj, nodes)))
    lookup = np.vectorize(lambda node: scale.get(int(node), np.nan), otypes=[np.float64])
    feats = {name: traces.feats[:, :, i] for i, name in enumerate(_core.feature_names())}
    d1_scaled = np.log(feats["d1"] / lookup(traces.ids[:, :, 0]))
    dk_scaled = np.log(feats["dk"] / lookup(traces.ids[:, :, k - 1]))
    candidates = {"d1_over_scale": d1_scaled, "dk_over_scale": dk_scaled, "d1": feats["d1"],
                  "dk_over_d1": feats["dk_over_d1"], "worst_over_dk": feats["worst_over_dk"]}
    for lo, hi in STAGE_GROUPS:
        part = slice(lo, hi + 1)
        out = {}
        for h_index, h in ((0, ws.config.horizons[0]), (-1, ws.config.horizons[-1])):
            p, g = pred[:, part, h_index], true[:, part, h_index]
            for name, f in candidates.items():
                out[f"rho_{name}_h{h}"] = dg.conditional_spearman(f[:, part], g, p)
        record(f"scale_{lo}_{hi}", "diagnosis_scale", stages=f"{lo}-{hi}", **out)
