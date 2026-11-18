"""Counted work at exactly equal recall on half B, nothing timed (task G, `counted` step).

For an experiment whose graph another codebase built (`graph_import`: the authors'
Faiss HNSW graph of GIST1M), this asks whether Budget Beam's saving over plain search
survives on that graph. It reads the pareto step's curves without timing them:
every configured policy at pareto's ladder (`ladders.plan_ladders`: coarse on half
A, placed near each target on half B, the 0.3-point bracket check), its distances
and expansions from the offline replay of the test traces (which the live loop
matches, tests/test_policies.py), read at exactly each curve target by pareto's rule,
with intervals over half-B queries.

Records, under results/<experiment>/counted/, each labelled LABEL ("counted,
imported graph" on an imported graph):
- import_check (imported graphs only): our plain search against the authors' plain
  HNSW on the same graph (`import_check.py`);
- <target>_<policy>: distances and expansions at the target, over fixed ef, with
  the bracket and the recall distribution there; on an imported graph also the
  source experiment's committed pareto record of the same policy (its own graph,
  not paired: `on_source_graph`);
- <pair>_<target>_<cost>: Budget Beam against fixed ef and against one_shot, and
  vs_rule_<target>_<cost> against the cheapest other rule, paired (rival / ours,
  above 1: Budget Beam needs less);
- authors_<row>_<target> (imported graphs only): each committed `baselines` record of
  the authors' methods on this graph, and fixed ef, one_shot and Budget Beam read at
  exactly that method's recall on the same queries (method's distances / ours,
  paired over the queries, as the baselines step reads their plain HNSW).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import data_dir
from ..data.vecs import read_vecs
from ..evaluate import (BRACKET_MAX, Curve, Resamples, at_target, bracket, bracket_ok,
                        interval, reach_share, speedup_at, verdict)
from ..metrics import tie_aware_recall
from ..official import matched
from ..views import best_rule
from .import_check import import_check, returned_distances, source_experiment
from .ladders import bracket_fields, check_brackets, plan_ladders, span
from .pareto import _recall_stats, distribution_at
from .setup import Workspace

STEP = "counted"
LABEL, LABEL_IMPORTED = "counted", "counted, imported graph"
COSTS = ("ndist", "nexp")
PAIRS = {"budget_beam_vs_fixed": "fixed", "budget_beam_vs_one_shot": "one_shot"}
AT_THEIR_RECALL = ("fixed", "one_shot", "budget_beam")
N_BOOT = 1000


def counted_curves(plan) -> tuple[dict, dict]:
    """{policy: Curve over its ladder} from the offline replay, and per-point rows."""
    curves, points = {}, {}
    for name, ladder in plan.ladders.items():
        spec, traces = plan.specs[name], plan.traces[name]
        outs = [spec.outcome(traces, knob) for knob in ladder]
        curves[name] = Curve(np.stack([o.recall for o in outs]).astype(np.float64),
                             {"ndist": np.stack([o.ndist for o in outs]).astype(np.float64),
                              "nexp": np.stack([o.nexp for o in outs]).astype(np.float64)})
        points[name] = [dict(policy=name, knob=spec.describe(knob),
                             recall_mean=float(o.recall.mean()), **_recall_stats(o.recall),
                             dist_mean=float(o.ndist.mean()),
                             expansions_mean=float(o.nexp.mean()),
                             model_calls_mean=float(spec.model_calls(traces, knob).mean()))
                        for knob, o in zip(ladder, outs)]
    return curves, points


def _source_pareto(cfg, policy: str, target: float) -> dict | None:
    """The source experiment's committed pareto record (its own graph), not paired."""
    if not cfg.graph_import:
        return None
    path = Path("results") / source_experiment(cfg) / "pareto" / f"{target}_{policy}.json"
    if not path.exists():
        return {"record": str(path), "missing": True}
    r = json.loads(path.read_text())
    return {"record": str(path), "git_sha": r.get("git_sha"), "graph": r["config"]["graph"],
            "target_in_range": r.get("target_in_range"),
            "dist_at_target": r.get("dist_at_target"),
            "dist_speedup_vs_fixed": r.get("dist_speedup_vs_fixed"),
            "exp_speedup_vs_fixed": r.get("exp_speedup_vs_fixed"),
            "time_speedup": r.get("time_speedup"),
            "note": "another graph and other traces (the source experiment's own); not paired"}


def _target_record(common, plan, curves, points, name, t, rs, bracket_max) -> dict:
    curve = curves[name]
    b = bracket(curve.recall.mean(1), t)
    return dict(common, kind="counted", target=t, policy=name, bracket=b,
                bracket_ok=bracket_ok(b, bracket_max),
                draws_reaching_target=reach_share(curve, t, rs),
                **bracket_fields(plan.candidates.get(name), t, bracket_max),
                **distribution_at(curve, points[name], t),
                dist_at_target=at_target(curve, t, "ndist"),
                exp_at_target=at_target(curve, t, "nexp"),
                dist_speedup_vs_fixed=speedup_at(curves["fixed"], curve, t, "ndist", rs),
                exp_speedup_vs_fixed=speedup_at(curves["fixed"], curve, t, "nexp", rs),
                n_ladder_points=len(plan.ladders[name]))


def _their_curve(ws, stem: Path, picked: np.ndarray, record: dict) -> Curve | None:
    """One authors' run as a one-point curve; None when its saved files are missing
    or do not reproduce the committed record's recall and distances."""
    if not Path(f"{stem}.ids.ivecs").exists():
        return None
    ids = read_vecs(f"{stem}.ids.ivecs")
    ndist = read_vecs(f"{stem}.ndist.ivecs")[:, 0].astype(np.float64)
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    recall = tie_aware_recall(returned_distances(ids, queries, ws.bundle.base), kth)
    if (len(ids) != len(picked) or abs(recall.mean() - record["recall_mean"]) > 1e-9
            or abs(ndist.mean() - record["dist_mean"]) > 1e-6):
        return None
    return Curve(recall[None, :].astype(np.float64), {"ndist": ndist[None, :]})


def authors_records(ws, common, curves, picked, rs) -> list[dict]:
    """Every committed authors' record on this graph, our rules at its recall."""
    src = source_experiment(ws.config)
    driver = data_dir() / src / "baselines" / "driver" / "official_count"
    out = []
    for path in sorted((Path("results") / src / "baselines").glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("kind") != "baselines":
            continue
        row = r.get("row") or r.get("method")
        record: dict = dict(common, kind="counted_vs_authors", row=row, method=r.get("method"),
                      efSearch=r.get("efSearch"), setting=r.get("setting", "authors"),
                      target=r["target"], ran=r.get("ran", True), refused=r.get("refused"),
                      committed={"record": str(path), "git_sha": r.get("git_sha")})
        theirs = None
        if record["ran"] and r.get("recall_mean") is not None:
            stem = driver / f"{row}_{r['target']}"
            theirs = _their_curve(ws, stem, picked, r)
            record["their_files"] = str(stem)
            record["files_reproduce_committed"] = theirs is not None
        if theirs is not None:
            level = float(theirs.recall.mean())
            record.update(recall_mean=level, dist_mean=float(theirs.point("ndist")[0]),
                          their_plain_dist_mean=r.get("plain_dist_mean"),
                          their_dist_speedup_vs_plain=r.get("dist_speedup_vs_plain"))
            for name in AT_THEIR_RECALL:
                point, draws = matched.matched_cost(curves[name], theirs, "ndist", rs)
                own, own_draws = theirs.point("ndist")[0], theirs.draws(rs, "ndist")[:, 0]
                record[f"{name}_dist_at_their_recall"] = (float(point) if np.isfinite(point)
                                                          else None)
                record[f"their_dist_over_{name}"] = (interval(own / point, own_draws / draws)
                                                     if np.isfinite(point) else None)
                record[f"{name}_reaches_their_recall"] = bool(np.isfinite(point))
            plain = r.get("plain_dist_mean")
            fixed = record["fixed_dist_at_their_recall"]
            record["fixed_over_their_plain"] = (fixed / plain if fixed and plain else None)
        out.append(record)
    return out


def run_counted(ws: Workspace, bracket_max: float = BRACKET_MAX) -> list[dict]:
    cfg, targets = ws.config, ws.config.curve_targets
    folder = cfg.results_dir / STEP
    plan = plan_ladders(ws, False, bracket_max)
    n = len(plan.picked)
    common: dict = dict(experiment=cfg.name, label=LABEL_IMPORTED if cfg.graph_import else LABEL,
                  timed=False, imported_graph=cfg.graph_import, reported_on="half_b",
                  n_queries=n)
    records = []
    if cfg.graph_import:
        check: dict = dict(common, kind="counted_import_check",
                     **import_check(ws, plan.traces_b, plan.picked))
        ws.record(folder, "import_check", **check)
        records.append(check)
        records += [dict(kind="counted_check_ef", **row) for row in check["per_ef"]]
        records += [dict(kind="counted_check_target", **row) for row in check["at_target"]]
    curves, points = counted_curves(plan)
    for name in curves:
        ws.record(folder, f"curve_{name}", **common, kind="counted_curve", policy=name,
                  recall_range=list(span(plan.candidates[name])), points=points[name])
    rs = Resamples(n, 1, N_BOOT)
    at = []
    for t in targets:
        for name in curves:
            record = _target_record(common, plan, curves, points, name, t, rs, bracket_max)
            record["on_source_graph"] = _source_pareto(cfg, name, t)
            ws.record(folder, f"{t}_{name}", **record)
            at.append(record)
    records += at
    check_brackets(at, bracket_max)
    rules = [name for name in cfg.policies if name not in ("fixed", "budget_beam")]
    for t in targets:
        for cost in COSTS:
            for pair, rival in PAIRS.items():
                ratio = speedup_at(curves[rival], curves["budget_beam"], t, cost, rs)
                record = dict(common, kind="counted_vs", target=t, pair=pair, cost=cost,
                              policy="budget_beam", rival=rival, ratio=ratio,
                              verdict=verdict(ratio))
                ws.record(folder, f"{pair}_{t}_{cost}", **record)
                records.append(record)
            record = dict(common, kind="counted_vs_rule", target=t, policy="budget_beam",
                          **best_rule(curves, rules, t, cost, rs))
            ws.record(folder, f"vs_rule_{t}_{cost}", **record)
            records.append(record)
    if cfg.graph_import:
        for record in authors_records(ws, common, curves, plan.picked, rs):
            ws.record(folder, f"authors_{record['row']}_{record['target']}", **record)
            records.append(record)
    return records
