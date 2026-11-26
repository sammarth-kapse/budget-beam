"""Real-load test of the search engine on this laptop (task B1): real concurrent searches
on an experiment's graph, kernel and models, test queries (half B) only, every knob from
half A. Opened read-only; nothing is built or cached; nothing under results/.

    PYTHONPATH=python ./.venv/bin/python -m demo.realload --exp msmarco1m --plan-only
    caffeinate -i env PYTHONPATH=python ./.venv/bin/python -m demo.realload --exp msmarco1m

Protocol (each phase prints as it starts): 1 plan; 3 quiet check; 4 warm-up (one untimed
pass of every method); 5a fixed ef's capacity, once per repeat (its median sets every
open-loop rate); 2 equal recall on the counted requests of every level and repeat (no
request served yet: fixed ef's capacity is measured first because the counted requests
depend on its rate; DECISIONS 29, see loadplan.py); 5b every other method's capacity at
its matched knob; 6 open loop (Poisson arrivals, levels in increasing order, method
order rotated every repeat); 7 closed loop (N users); 8 checks on every run; 9 run.json
rewritten after every run ("running", then "complete"; "incomplete" with the reason).

Output (refused if it exists): $BUDGET_BEAM_DATA/app/loadtest/<exp>/<run_id>/run.json and
requests_<n>.npz per run. The page view is demo/loadview.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.experiments.setup import Workspace, load_config
from budget_beam.records import code_state, machine, resolved
from budget_beam.server import request_plan

from . import loadmeasure as M
from .load import REPO, open_read_only
from .loadplan import Method, Plan, build_methods, counted_open, estimate, match_methods, \
    mean_dist, open_requests
from .quiet import quiet_check
from .wording import (LOADTEST_CLOSED, LOADTEST_ENGINE, LOADTEST_ENGINE_CLOSED,
                      LOADTEST_NOT_QUIET, LOADTEST_OPEN, LOADTEST_REAL, TEST_QUERIES)

SCHEMA = "bb.loadtest/1"
RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
NAME = re.compile(r"^[A-Za-z0-9_]+$")


class Refused(RuntimeError):
    """The run did not start (machine not quiet, folder exists, too many workers)."""


class Stopped(RuntimeError):
    """The stop flag was set between runs."""


def loadtest_root() -> Path:
    return data_dir() / "app" / "loadtest"


def max_workers() -> int:
    perf = machine().get("performance_cores") or os.cpu_count() or 2
    return max(1, int(perf) - 1)


def output_folder(root: Path, plan: Plan) -> Path:
    if not (NAME.match(plan.experiment) and RUN_ID.match(plan.run_id)):
        raise Refused(f"experiment and run id must match {NAME.pattern} and {RUN_ID.pattern}")
    folder = root / plan.experiment / plan.run_id
    for forbidden in (REPO / "results", data_dir() / plan.experiment):
        if folder.resolve().is_relative_to(forbidden.resolve()):
            raise Refused(f"{folder} is inside {forbidden}; the load test never writes there")
    if folder.exists():
        raise Refused(f"{folder} exists; a load-test folder is never overwritten")
    return folder


def recorded_capacity(repo: Path, experiment: str) -> float | None:
    """fixed ef's capacity in the recorded loaded runs (quiet run 2), for estimates only."""
    for path in sorted((repo / "results" / experiment / "loaded").glob("*_fixed.json")):
        value = json.loads(path.read_text()).get("fixed_capacity_per_s")
        if value:
            return float(value)
    return None


def capacity_guess(ws: Workspace, methods: dict[str, Method], fixed: float | None) -> dict:
    """Each method's capacity guessed as fixed ef's scaled by mean distances (estimate)."""
    if not fixed:
        return {m: None for m in methods}
    base = mean_dist(ws, methods["fixed"])
    return {mid: (fixed * base / mean_dist(ws, m) if m.status == "run" else None)
            for mid, m in methods.items()}


class Writer:
    """run.json, rewritten after every run (write then rename, so a crash leaves the last
    complete version)."""

    def __init__(self, folder: Path, doc: dict):
        self.folder, self.doc = folder, doc
        folder.mkdir(parents=True, exist_ok=False)
        self.save()

    def save(self) -> None:
        tmp = self.folder / "run.json.tmp"
        tmp.write_text(json.dumps(self.doc, indent=1, default=_plain))
        os.replace(tmp, self.folder / "run.json")

    def finish(self, status: str, reason: str | None = None) -> None:
        self.doc.update(status=status, status_reason=reason,
                        finished=datetime.now().isoformat(timespec="seconds"))
        self.save()


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON: {type(value)}")


def _say(progress, text: str) -> None:
    progress(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")


def describe_plan(ws: Workspace, plan: Plan, methods: dict[str, Method], guess: dict,
                  fixed_capacity: float | None, guess_source: str) -> dict:
    rates = {str(lv): (lv * fixed_capacity if fixed_capacity else None) for lv in plan.levels}
    return {"plan": plan.as_dict(), "methods": [m.describe() for m in methods.values()],
            "capacity_estimate_per_s": guess, "capacity_estimate_source": guess_source,
            "open_loop_rates_per_s_estimate": rates,
            "requests_per_open_run_estimate": {lv: (int(r * (plan.warmup + plan.seconds))
                                                    if r else None) for lv, r in rates.items()},
            "estimate": estimate(plan, guess), "max_workers": max_workers(),
            "test_queries": len(ws.half_b)}


def new_doc(ws: Workspace, plan: Plan, gate: dict, label: str, quiet: bool) -> dict:
    """A run document (run.json's shape) before any run: status "running"."""
    cfg = ws.config
    return {"schema": SCHEMA, "kind": "real_load", "status": "running", "status_reason": None,
            "label": label, "experiment": cfg.name, "run_id": plan.run_id, "pid": os.getpid(),
            "started": datetime.now().isoformat(timespec="seconds"), "finished": None,
            "config": resolved(cfg), **code_state(), **machine(),
            "date": datetime.now().date().isoformat(), "quiet": quiet,
            "how": {"engine_only": LOADTEST_ENGINE, "engine_only_closed": LOADTEST_ENGINE_CLOSED,
                    "queries": TEST_QUERIES, "n_test_queries": len(ws.half_b),
                    "target": plan.target, "workers": plan.workers, "k": cfg.k,
                    "open_loop": LOADTEST_OPEN, "closed_loop": LOADTEST_CLOSED,
                    "order_note": "fixed ef's capacity is measured before the knobs are "
                                  "matched: the counted requests depend on its rate"},
            "plan": plan.as_dict(), "methods": {}, "quiet_checks": [gate], "warm_up": None,
            "capacity": {}, "open_loop_rates_per_s": None, "runs": [], "failed_check": None}


def warm_up(served: M.Served, running: list[Method]) -> dict:
    """Phase 4: one untimed pass of every method (it also checks live against replay)."""
    for m in running:
        served.check_method(m)
    return {"done": True, "measured": False, "methods": [m.id for m in running],
            "what": "one untimed pass of every method over every test query at its "
                    "calibration knob, so the graph and vectors are in memory"}


def set_rates(ws: Workspace, plan: Plan, doc: dict, fixed_capacity: float) -> tuple[dict, dict]:
    """Every open-loop rate from fixed ef's capacity, and each (level index, repeat)'s
    request timetable."""
    rates = {lv: lv * fixed_capacity for lv in plan.levels}
    doc["open_loop_rates_per_s"] = {str(lv): r for lv, r in rates.items()}
    doc["fixed_capacity_per_s"] = fixed_capacity
    nq = len(ws.half_b)
    return rates, {(li, r): open_requests(nq, rates[lv], plan, plan.open_seed(li, r))
                   for li, lv in enumerate(plan.levels) for r in range(plan.repeats)}


def match(ws: Workspace, plan: Plan, methods: dict[str, Method], served: M.Served,
          open_plans: dict, doc: dict, progress) -> list[Method]:
    """Phase 2: equal recall on the counted requests of every level and repeat, then each
    method's checked expectations at its matched knob; returns the methods that run."""
    match_methods(ws, methods, [w[counted_open(a, plan)] for w, a in open_plans.values()])
    running = [m for m in methods.values() if m.status == "run"]
    doc["methods"] = {m.id: m.describe() for m in methods.values()}
    for m in running:
        _say(progress, f"  {m.id}: knob {m.knob_half_a} -> {m.knob}")
        served.expected[m.id] = served.check_method(m)
    return running


def serve_run(served: M.Served, plan: Plan, m: Method, kind: str, which, arrival, setting,
              rate: float | None = None) -> tuple[dict, dict]:
    """One run: served, checked (step 8) and measured; (its arrays, its run.json entry
    without n, repeat, seed, quiet_check and file)."""
    began = time.monotonic()
    if kind == "open_loop":
        arrays, raw = M.serve_open(served, m, which, arrival, plan)
    else:
        arrays, raw = M.serve_closed(served, m, which, setting, plan)
    wall = time.monotonic() - began
    arrays["fixed_hits"] = served.expected["fixed"]["hits"][arrays["query_index"]].astype(
        np.uint8)
    lo, hi = M.window(plan, kind)
    expected = None if m.load_gain > 0 else served.expected[m.id]
    checks = M.check_run(arrays, raw, kind, expected, len(which), setting
                         if kind == "closed_loop" else None)
    values, reasons, quantiles = M.measures(arrays, kind, lo, hi, served.k, rate)
    return arrays, {"kind": kind, "method": m.id,
                    "load": setting if kind == "open_loop" else None,
                    "clients": setting if kind == "closed_loop" else None,
                    "window": [lo, hi], "wall_seconds": wall, "checks": checks,
                    "measures": values, "reasons": reasons, "latency_quantiles_ms": quantiles}


def say_run(progress, entry: dict) -> None:
    values, kind = entry["measures"], entry["kind"]
    flag = " overloaded" if values.get("overloaded") else ""
    setting = entry["load"] if kind == "open_loop" else entry["clients"]
    _say(progress, f"  {kind} {entry['method']} {'load' if kind == 'open_loop' else 'users'} "
                   f"{setting} repeat {entry['repeat']}: p99 {values['latency_ms_p99']:.3f} "
                   f"ms, {values['throughput_per_s']:,.0f}/s, recall "
                   f"{values['recall_mean']:.4f}{flag}")


def run(ws: Workspace, plan: Plan, progress=print, stop: threading.Event | None = None,
        repo: Path = REPO, root: Path | None = None, gate: dict | None = None,
        quiet=quiet_check) -> Path:
    """Runs the whole protocol; returns the output folder. Raises Refused before writing,
    and CheckFailed / Stopped after marking run.json incomplete."""
    if plan.workers > max_workers():
        raise Refused(f"{plan.workers} workers > performance cores - 1 = {max_workers()} "
                      "(one core drives the arrivals)")
    gate = gate or quiet("start")
    if not gate["ok_to_start"] and not plan.not_quiet:
        raise Refused(f"not quiet: {', '.join(gate['not_ok_because'])} (--not-quiet runs anyway "
                      "and labels every run 'not a quiet machine')")
    folder = output_folder(root or loadtest_root(), plan)
    _say(progress, "phase 1: plan")
    methods = build_methods(ws, plan, repo)
    label = LOADTEST_REAL + (f"; {LOADTEST_NOT_QUIET}" if plan.not_quiet else "")
    doc = new_doc(ws, plan, gate, label, quiet=not plan.not_quiet)
    writer = Writer(folder, doc)
    try:
        _protocol(ws, plan, methods, writer, progress, stop, quiet)
    except M.CheckFailed as err:
        doc["failed_check"] = str(err)
        writer.finish("incomplete", f"check failed: {err}")
        raise
    except Stopped:
        writer.finish("incomplete", "stopped by request")
        raise
    except BaseException as err:
        writer.finish("incomplete", f"interrupted: {type(err).__name__}: {err}")
        raise
    writer.finish("complete")
    _say(progress, f"phase 9: complete, {folder}")
    return folder


def _protocol(ws, plan: Plan, methods: dict[str, Method], writer: Writer, progress, stop,
              quiet) -> None:
    doc, served = writer.doc, M.Served(ws)
    running = [m for m in methods.values() if m.status == "run"]
    doc["methods"] = {m.id: m.describe() for m in methods.values()}

    def check(when):
        doc["quiet_checks"].append(quiet(when))
        writer.save()
        return len(doc["quiet_checks"]) - 1

    def halt():
        if stop is not None and stop.is_set():
            raise Stopped

    _say(progress, "phase 3: quiet check")
    check("before warm-up")
    _say(progress, "phase 4: process warm-up (one untimed pass of every method)")
    doc["warm_up"] = warm_up(served, running)
    writer.save()

    def capacities(names, phase):
        for r in range(plan.repeats):
            halt()
            q = check(f"{phase}, repeat {r}")
            for mid in plan.order(names, r):
                value = M.capacity(served, methods[mid], plan.workers)
                doc["capacity"].setdefault(mid, []).append(
                    {"repeat": r, "per_s": value, "quiet_check": q})
                writer.save()
                _say(progress, f"  capacity {mid} repeat {r}: {value:,.0f} requests/s")
                time.sleep(plan.idle)

    _say(progress, "phase 5a: capacity of fixed ef (sets every open-loop rate)")
    capacities(["fixed"], "capacity of fixed ef")
    fixed_capacity = float(np.median([c["per_s"] for c in doc["capacity"]["fixed"]]))
    rates, open_plans = set_rates(ws, plan, doc, fixed_capacity)
    nq = len(ws.half_b)

    _say(progress, "phase 2: equal recall on the counted requests of every level and repeat")
    running = match(ws, plan, methods, served, open_plans, doc, progress)
    writer.save()

    _say(progress, "phase 5b: capacity of every other method at its matched knob")
    capacities([m.id for m in running if m.id != "fixed"], "capacity of the other methods")
    cap = {mid: float(np.median([c["per_s"] for c in v])) for mid, v in doc["capacity"].items()}

    def one(kind, mid, which, arrival, setting, r, seed, q, rate=None):
        halt()
        n = len(doc["runs"])
        arrays, entry = serve_run(served, plan, methods[mid], kind, which, arrival, setting,
                                  rate)
        file = f"requests_{n}.npz"
        np.savez_compressed(writer.folder / file, **arrays)
        doc["runs"].append({"n": n, "kind": kind, "method": mid, "load": entry["load"],
                            "clients": entry["clients"], "repeat": r, "seed": seed,
                            "quiet_check": q, "file": file, **entry})
        writer.save()
        say_run(progress, doc["runs"][-1])
        time.sleep(plan.idle)

    names = [m.id for m in running]
    _say(progress, "phase 6: open loop")
    for r in range(plan.repeats):
        q = check(f"open loop, repeat {r}")
        for li, lv in enumerate(plan.levels):
            which, arrival = open_plans[li, r]
            for mid in plan.order(names, r):
                one("open_loop", mid, which, arrival, lv, r, plan.open_seed(li, r), q, rates[lv])
    _say(progress, "phase 7: closed loop")
    horizon = plan.warmup + plan.closed_seconds
    for r in range(plan.repeats):
        q = check(f"closed loop, repeat {r}")
        for ci, c in enumerate(plan.clients):
            size = int(np.ceil(2 * max(cap.values()) * horizon)) + c
            which = request_plan(nq, size, plan.closed_seed(ci, r))
            for mid in plan.order(names, r):
                one("closed_loop", mid, which, None, c, r, plan.closed_seed(ci, r), q)


def plan_only(ws: Workspace, plan: Plan, repo: Path = REPO, guess: float | None = None) -> dict:
    """The whole plan, the knobs (matched at the estimated capacity), request counts and a
    run-time estimate; writes nothing."""
    methods = build_methods(ws, plan, repo)
    fixed = guess or recorded_capacity(repo, plan.experiment)
    source = ("--capacity-guess" if guess else "the recorded loaded runs' fixed ef capacity "
              "(quiet run 2); each method scaled by its mean distances" if fixed else "none")
    if fixed:
        plans = [w[counted_open(a, plan)] for (w, a) in
                 (open_requests(len(ws.half_b), lv * fixed, plan, plan.open_seed(li, r))
                  for li, lv in enumerate(plan.levels) for r in range(plan.repeats))]
        match_methods(ws, methods, plans)
    out = describe_plan(ws, plan, methods, capacity_guess(ws, methods, fixed), fixed, source)
    out["knobs_note"] = ("knobs matched at the estimated capacity; the run matches them again "
                         "at fixed ef's measured capacity" if fixed else
                         "no capacity estimate: calibration knobs only")
    return out


def print_plan(info: dict, progress=print) -> None:
    p, e = info["plan"], info["estimate"]
    progress(f"plan: {p['experiment']} target {p['target']} workers {p['workers']} (max "
             f"{info['max_workers']}), {info['test_queries']} test queries")
    progress(f"  open loop levels {p['levels']} x {p['seconds']:g} s (+{p['warmup']:g} s warm-up), "
             f"closed loop users {p['clients']} x {p['closed_seconds']:g} s, repeats "
             f"{p['repeats']}, idle {p['idle']:g} s")
    progress(f"  capacity estimate: {info['capacity_estimate_source']}")
    for m in info["methods"]:
        c = info["capacity_estimate_per_s"].get(m["id"])
        progress(f"  {m['id']:<26} {m['status']:<8} knob {m['knob_calibration']} -> {m['knob']}"
                 f"{'' if m['cap'] is None else ' cap ' + str(m['cap'])}"
                 f"{'' if c is None else f', ~{c:,.0f}/s'}{'' if not m['reason'] else '; ' + m['reason']}")
    progress(f"  {info['knobs_note']}")
    for lv, n in info["requests_per_open_run_estimate"].items():
        rate = info["open_loop_rates_per_s_estimate"][lv]
        progress(f"  load {lv}: {'?' if rate is None else f'{rate:,.0f}'} requests/s, "
                 f"{'?' if n is None else f'{n:,}'} requests per run")
    if e["available"]:
        progress(f"  requests: {e['open_loop_requests']:,} open loop, ~{e['closed_loop_requests']:,}"
                 f" closed loop; at most {e['disk_bytes_at_most'] / 2**30:.1f} GiB of npz")
        progress(f"  run time: {e['total_seconds'] / 60:.0f} min (open loop "
                 f"{e['open_loop_seconds'] / 60:.0f} min, of which queue drain "
                 f"{e['of_which_queue_drain_seconds'] / 60:.1f} min; closed loop "
                 f"{e['closed_loop_seconds'] / 60:.0f} min; capacity "
                 f"{e['capacity_seconds'] / 60:.1f} min; checks and files after each of "
                 f"{e['n_runs']} runs {e['bookkeeping_seconds'] / 60:.1f} min); not included: "
                 f"{e['not_included']}")
    else:
        progress(f"  run time: unknown ({e['reason']})")


def make_plan(args, cfg) -> Plan:
    load = cfg.load
    return Plan(experiment=cfg.name, target=float(args.target or load["target"]),
                workers=int(args.workers or load["workers"]),
                load_gain=float(load.get("load_gain", 0.0)),
                methods=tuple(args.methods) if args.methods else Plan.methods,
                levels=tuple(args.levels), clients=tuple(args.clients), warmup=args.warmup,
                seconds=args.seconds, closed_seconds=args.closed_seconds, repeats=args.repeats,
                idle=args.idle, not_quiet=args.not_quiet,
                run_id=args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S"))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--exp", required=True)
    p.add_argument("--config", help="config file (default configs/<exp>.yaml)")
    p.add_argument("--target", type=float)
    p.add_argument("--workers", type=int)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--levels", type=float, nargs="+", default=list(Plan.levels))
    p.add_argument("--clients", type=int, nargs="+", default=list(Plan.clients))
    p.add_argument("--warmup", type=float, default=Plan.warmup)
    p.add_argument("--seconds", type=float, default=Plan.seconds)
    p.add_argument("--closed-seconds", type=float, default=Plan.closed_seconds)
    p.add_argument("--repeats", type=int, default=Plan.repeats)
    p.add_argument("--idle", type=float, default=Plan.idle)
    p.add_argument("--not-quiet", action="store_true",
                   help="run on a machine that is not quiet; every run is labelled so")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--run-id")
    p.add_argument("--capacity-guess", type=float,
                   help="fixed ef's capacity (requests/s) for --plan-only's estimate")
    args = p.parse_args(argv)
    os.chdir(REPO)
    gate = None if args.plan_only else quiet_check("start, before opening the experiment")
    if gate is not None and not gate["ok_to_start"] and not args.not_quiet:
        raise SystemExit(f"refused: not quiet: {', '.join(gate['not_ok_because'])}")
    cfg = load_config(args.config or REPO / "configs" / f"{args.exp}.yaml")
    if cfg.name != args.exp:
        raise SystemExit(f"{args.config} is experiment {cfg.name}, not {args.exp}")
    from .embedding import SIBLINGS
    if cfg.name in SIBLINGS:  # task UI-EB: Results page only, never the Load Test page
        raise SystemExit(f"{cfg.name} is another embedding, shown on the Results page only")
    plan = make_plan(args, cfg)
    if not args.plan_only and plan.workers > max_workers():
        raise SystemExit(f"refused: {plan.workers} workers > {max_workers()}")
    print("opening the experiment read-only", flush=True)
    ws, _ = open_read_only(cfg)
    if args.plan_only:
        print_plan(plan_only(ws, plan, guess=args.capacity_guess))
        print("plan only: nothing written")
        return
    try:
        folder = run(ws, plan, progress=lambda s: print(s, flush=True), gate=gate)
    except (Refused, M.CheckFailed, Stopped) as err:
        raise SystemExit(f"{type(err).__name__}: {err}")
    print(f"wrote {folder}")


if __name__ == "__main__":
    sys.exit(main())
