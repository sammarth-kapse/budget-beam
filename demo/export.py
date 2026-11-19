"""Writes the demo screen's one JSON: counted replays of held-out queries.

    PYTHONPATH=python python -m demo.export --exp msmarco1m --n 500 --seed 0

Reads the experiment's caches (never builds them), draws n half-B queries,
replays fixed ef, Budget Beam and one_shot at their half-A knobs at every curve
target, adds fixed ef at the list size matched to Budget Beam's recall on these
queries, checks each stop against the untimed live search, and copies the
reported numbers from committed records. Writes $BUDGET_BEAM_DATA/demo/<exp>.json
and nothing else. Nothing is timed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.evaluate import paired_ratio_ci, summarize
from budget_beam.experiments.offline import MATCH_TOLERANCE
from budget_beam.experiments.setup import ExperimentConfig, load_config
from budget_beam.policies import Outcome
from budget_beam.records import code_state, machine, resolved

from .encode import DESCRIPTION, encode_path, float32_text
from .load import REPO, open_read_only, sample_half_b
from .matched import losses, matched_fixed
from .picks import pick, pick_matched
from .recorded import NOTE, recorded
from .rules import (RULES, half_a_knob, horizon_scores, oracle_price, oracle_rule, run_rule,
                    specs)

STATEMENT = "counted replays at half-A knobs; no time measured"
DECISION_CODES = ("per checkpoint: 1 = Budget Beam's best score >= its price (continue), "
                  "0 = below it (stop), - = the last checkpoint (the policy is not asked)")


def aggregate(run: dict, fixed: dict, target: float) -> dict:
    """`evaluate.summarize` of the exported per-query values (recall in float32, as the
    replay holds it), with model calls and fixed ef's distances over this rule's."""
    ndist = run["ndist"].astype(np.float64)
    out = summarize(Outcome(run["recall"].astype(np.float32), ndist,
                            run["nexp"].astype(np.float64)), target)
    if "calls" in run:
        out["model_calls_mean"] = float(run["calls"].mean())
    out["dist_ratio_over_fixed"] = list(paired_ratio_ci(fixed["ndist"].astype(np.float64),
                                                        ndist))
    # As in the offline step: a distance ratio at unequal recall is not a saving.
    gap = out["recall_mean"] - float(fixed["recall"].astype(np.float32).mean())
    out["recall_gap_vs_fixed"], out["matched"] = gap, abs(gap) <= MATCH_TOLERANCE
    return out


def offline_knob(repo: Path, experiment: str, target: float, rule: str, knob: float) -> dict:
    """The committed offline record's knob at this target, if there is one (0.95 and
    0.97 by default), and whether the export's half-A knob equals it."""
    relative = Path("results") / experiment / "offline" / f"{target}_{rule}.json"
    if not (repo / relative).exists():
        return {"path": "none"}
    record = json.loads((repo / relative).read_text())
    return {"path": str(relative), "knob": record.get("knob"), "git_sha": record.get("git_sha"),
            "equal": record.get("knob") == knob}


def decisions(best: np.ndarray, price: float, grid: tuple, stops: np.ndarray) -> list[str]:
    """Thresholds the C++ scores at the price, as `BudgetBeam.stops` does, and checks that
    each query's first stop is where the replay and live search stopped."""
    go = best >= np.float32(price)
    first_stop = np.where((~go[:, :-1]).any(1), (~go[:, :-1]).argmax(1), len(grid) - 1)
    if not np.array_equal(np.asarray(grid)[first_stop], stops):
        raise RuntimeError(f"decisions at price {price} do not give Budget Beam's stops")
    return ["".join("1" if g else "0" for g in row[:-1]) + "-" for row in go]


def _entry(run: dict, i: int) -> dict:
    out = {"stop": int(run["stop"][i]), "dist": int(run["ndist"][i]),
           "exp": int(run["nexp"][i]), "recall": float(run["recall"][i])}
    if "calls" in run:
        out["calls"] = int(run["calls"][i])
    return out


def _meta(ws, cfg: ExperimentConfig, n: int, seed: int, split: dict, files: dict) -> dict:
    config = resolved(cfg)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    caches = {name: {"path": os.path.relpath(path, data_dir()), "bytes": path.stat().st_size}
              for name, path in files.items()}
    return {"experiment": cfg.name, "dataset": dict(cfg.dataset),
            "graph": {"kind": ws.graph.kind, **ws.graph.meta},
            "n_base": int(ws.bundle.base.shape[0]), "dim": int(ws.bundle.base.shape[1]),
            "k": cfg.k, "grid": list(cfg.grid), "horizons": list(cfg.horizons),
            "targets": list(cfg.curve_targets), "rules": list(RULES),
            **code_state(), "chip": machine()["chip"], "config_digest": digest,
            "config": config, "queries_from": "half_b", "n": n, "seed": seed,
            "half_sizes": {"train": len(ws.bundle.train), "half_a": len(ws.half_a),
                           "half_b": len(ws.half_b)},
            "split_check": split, "statement": STATEMENT, "path_encoding": DESCRIPTION,
            "decision_codes": DECISION_CODES, "recorded_note": NOTE,
            "units": {"dist": "distance computations", "exp": "node expansions",
                      "recall": "tie-aware recall@k (metrics.py)",
                      "ratio": "Budget Beam's predicted recall gain per extra distance"},
            "caches": caches, "date": date.today().isoformat()}


def build(cfg: ExperimentConfig, n: int, seed: int, repo: Path = REPO) -> dict:
    if cfg.budget_beam:
        raise ValueError(f"budget_beam overrides {cfg.budget_beam}: the demo shows the "
                         "default configuration only")
    ws, files = open_read_only(cfg)
    rows, split = sample_half_b(ws, n, seed)
    traces, traces_a = ws.test.subset(rows), ws.test.subset(ws.half_a)
    rule_specs, k, grid = specs(ws), cfg.k, tuple(cfg.grid)
    per_horizon, best = horizon_scores(ws, traces)
    shown_ratio, shown_best = per_horizon.copy(), best.copy()
    shown_ratio[:, -1] = shown_best[:, -1] = np.nan  # the policy is not asked there
    targets, runs_by_target, oracle_by_target, decisions_by_target = {}, {}, {}, {}
    matched_by_target = {}
    for target in cfg.curve_targets:
        key = f"{target}"
        knobs = {name: half_a_knob(spec, traces_a, target) for name, spec in rule_specs.items()}
        for name, knob in knobs.items():
            knob["offline_record"] = offline_knob(repo, cfg.name, target, name, knob["knob"])
        runs = {name: run_rule(ws, spec, knobs[name]["knob"], rows, traces)
                for name, spec in rule_specs.items()}
        bb, fixed = runs["budget_beam"], runs["fixed"]
        bb["work_differs"] = (bb["ndist"] != bb["path_ndist"]) | (bb["nexp"] != bb["path_nexp"])
        bb_in_range = knobs["budget_beam"]["in_range"] and knobs["budget_beam"]["reached"]
        matched_block, matched = matched_fixed(ws, rule_specs["fixed"], rows, traces, runs,
                                               target, bb_in_range)
        price, reached = oracle_price(traces_a, target)
        oracle = oracle_rule(ws, traces, price)
        decisions_by_target[key] = decisions(best, knobs["budget_beam"]["knob"], grid,
                                             bb["stop"])
        targets[key] = {
            "knobs": knobs, "price": knobs["budget_beam"]["knob"],
            "oracle": {"price": price, "reached_half_a": reached, "priced_in": "ndist"},
            "aggregates": {**{name: aggregate(run, fixed, target) for name, run in runs.items()},
                           "oracle": aggregate(oracle, fixed, target)},
            "budget_beam_work_differs": int(bb["work_differs"].sum()),
            "fixed_matched": matched_block,
            "picks": {**pick(fixed, bb, rows), **pick_matched(matched, bb, rows)},
            "recorded": recorded(repo, cfg.name, target)}
        runs_by_target[key], oracle_by_target[key] = runs, oracle
        matched_by_target[key] = matched
    queries = []
    hits = np.rint(traces.list_recall[:, k:] * k).astype(np.int64)
    for i, row in enumerate(rows):
        entry = {"position": i, "test_index": int(row),
                 "path": encode_path(hits[i], traces.list_work[i, k:, 0],
                                     traces.list_work[i, k:, 1], k),
                 "checkpoints": {"dist": traces.work[i, :, 0].tolist(),
                                 "exp": traces.work[i, :, 1].tolist(),
                                 "hits": np.rint(traces.recall[i] * k).astype(int).tolist(),
                                 "ratio": [float32_text(r) for r in shown_ratio[i]],
                                 "best": float32_text(shown_best[i])},
                 "rules": {}, "oracle": {}, "decisions": {}}
        for key, runs in runs_by_target.items():
            entry["rules"][key] = {name: _entry(run, i) for name, run in runs.items()}
            bb = entry["rules"][key]["budget_beam"]
            bb["work_differs"] = bool(runs["budget_beam"]["work_differs"][i])
            if bb["work_differs"]:
                bb["path_dist"] = int(runs["budget_beam"]["path_ndist"][i])
                bb["path_exp"] = int(runs["budget_beam"]["path_nexp"][i])
            matched = matched_by_target[key]
            entry["rules"][key]["fixed_matched"] = None if matched is None else _entry(matched, i)
            bb["loss_vs_matched"] = (None if matched is None
                                     else bool(losses(matched, runs["budget_beam"])[i]))
            entry["oracle"][key] = _entry(oracle_by_target[key], i)
            entry["decisions"][key] = decisions_by_target[key][i]
        queries.append(entry)
    return {"meta": _meta(ws, cfg, n, seed, split, files), "targets": targets,
            "queries": queries}


def write(doc: dict, name: str) -> Path:
    folder = data_dir() / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    path, tmp = folder / f"{name}.json", folder / f".{name}.json.tmp"
    tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, path)
    return path


def _ratio_text(ratio: list) -> str:
    est, lo, hi = ratio
    return f"{est:.3f}x" + ("" if lo is None else f" [{lo:.3f}, {hi:.3f}]")


def summary(doc: dict) -> str:
    lines = [f"{doc['meta']['experiment']}: {doc['meta']['n']} half-B queries "
             f"(seed {doc['meta']['seed']}); {STATEMENT}"]
    for key, t in doc["targets"].items():
        agg, picks = t["aggregates"], t["picks"]
        recalls = " ".join(f"{name} {agg[name]['recall_mean']:.4f}" for name in RULES)
        matched = "matched" if agg["budget_beam"]["matched"] else "NOT matched"
        outside = [name for name, knob in t["knobs"].items()
                   if not (knob["in_range"] and knob["reached"])]
        out_of_range = f"; OUT OF RANGE on half A: {', '.join(outside)}" if outside else ""
        knobs_equal = [k["offline_record"].get("equal") for k in t["knobs"].values()]
        offline = ("; knobs equal the offline records" if all(knobs_equal) else
                   "; KNOBS DIFFER from the offline records" if False in knobs_equal else "")
        lines.append(f"  {key}: recall {recalls}; fixed ef's distances over Budget Beam's "
                     f"{_ratio_text(agg['budget_beam']['dist_ratio_over_fixed'])} "
                     f"(recall {matched}){offline}{out_of_range}; "
                     f"losses {picks['loss']['pool'] if picks['loss'] else 0}; "
                     f"work differs on {t['budget_beam_work_differs']}")
        m = t["fixed_matched"]
        if m["list_size"] is None:
            lines.append(f"    matched fixed ef: no list size reaches Budget Beam's "
                         f"{m['budget_beam_recall_mean']:.4f} (max {m['max_recall_mean']:.4f})")
        else:
            lines.append(f"    matched fixed ef: L = {m['list_size']}, recall "
                         f"{m['recall_mean']:.4f} >= {m['budget_beam_recall_mean']:.4f} "
                         f"(L - 1: {m['recall_mean_one_smaller']}); its distances over "
                         f"Budget Beam's {_ratio_text(m['dist_ratio_over']['budget_beam'])}; "
                         f"losses {m['losses']}; hard_median pool "
                         f"{picks['hard_median']['pool'] if picks['hard_median'] else 0}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", required=True, help="experiment name (configs/<exp>.yaml)")
    parser.add_argument("--n", type=int, default=500, help="half-B queries to draw")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, help="config file (default configs/<exp>.yaml)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config or REPO / "configs" / f"{args.exp}.yaml")
    if cfg.name != args.exp:
        raise SystemExit(f"the config names experiment {cfg.name!r}, not {args.exp!r}")
    start = time.perf_counter()
    doc = build(cfg, args.n, args.seed)
    path = write(doc, cfg.name)
    print(summary(doc))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB) in "
          f"{time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
