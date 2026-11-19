"""One half-B query searched live, every method at its half-A knob (task D3).

The server loads one experiment at a time, read-only: graph, models and traces
from the caches (`load.open_read_only`), half-A knobs and the tuned rivals' rules
from `methods.MethodTable` (the holdout step's readers). For a query it:

1. traces the query live (`traces.collect`, list curves included) and checks the
   features, work, recall and list curves equal the cached half-B traces;
2. runs every method with the untimed live search (`rules.run_rule`: the C++
   policies; the stop, work and recall must equal the replay of the cached traces)
   and, where the export stored this query, checks every stop, distance count,
   expansion count, recall and model-call count equals the stored one;
3. times each method on this query: `TimedSearch.run_pass`, the timed loop of the
   recorded runs, called once per method per round for `runs` rounds in rotated
   order. Each run is the same query again, so its data is in the CPU caches
   (warm), unlike the recorded runs' cold passes. Every timed run must end at the
   checked stop with the checked work;
4. for the app's time axis, runs the plain staged search over the whole grid and
   each method on the instrumented pass with a clock at every checkpoint
   (`TimedSearch.run_instrumented_stages`, cpp/src/probed_query.cpp; never the timed
   loop), `PROBE_RUNS` rounds in rotated order. The plain search's work at every
   checkpoint must equal the cached trace's, and each method must stop where the
   checked search did. Its times are slower than the timed loop's (extra clocks)
   and are shown only as "live, this laptop".

Any mismatch raises `LiveMismatch`; the server then answers with the error, never
a number. Nothing is written anywhere.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from budget_beam import _core
from budget_beam.config import data_dir
from budget_beam.experiments.setup import load_config
from budget_beam.policies import oracle_stops
from budget_beam.traces import Traces, collect

from .encode import encode_path, float32_text
from .export import decisions, entry
from .load import REPO, open_read_only
from .matched import matched_fixed
from .methods import METHODS, MethodTable
from .rules import horizon_scores, run_rule

MIN_RUNS = 100
PROBE_RUNS = 30
PROBE_NOTE = ("live, this laptop: cumulative time at each checkpoint from the instrumented "
              "pass (TimedSearch.run_instrumented_stages: clocks at every checkpoint, never "
              "in the timed loop), median of {runs} runs of this query in rotated order; "
              "warm caches, not a quiet machine, a little slower than the timed loop")
TIMING_NOTE = ("live on this laptop: the same query searched {runs} times per method in "
               "rotated order (TimedSearch.run_pass, the recorded runs' timed loop); warm "
               "caches, not a quiet machine; median and p10 / p90 in ms")


class LiveMismatch(RuntimeError):
    """The live search disagrees with the replay or the export: no number is given."""


def _same(name: str, a, b) -> None:
    a, b = np.asarray(a), np.asarray(b)
    nan = a.dtype.kind == "f" and b.dtype.kind == "f"  # list curves are NaN below L = k
    if a.shape != b.shape or not np.array_equal(a, b, equal_nan=nan):
        raise LiveMismatch(f"{name}: the live search differs from the cached replay")


class Live:
    """One loaded experiment."""

    def __init__(self, experiment: str, config: Path | None = None, progress=print,
                 repo: Path = REPO):
        cfg = load_config(config or repo / "configs" / f"{experiment}.yaml")
        if cfg.name != experiment:
            raise ValueError(f"the config names experiment {cfg.name!r}, not {experiment!r}")
        if cfg.budget_beam:
            raise ValueError("budget_beam overrides: the demo runs the default configuration")
        progress("opening the graph and models")
        self.ws, _ = open_read_only(cfg)
        self.cfg, self.k, self.grid = cfg, cfg.k, tuple(cfg.grid)
        self.table = MethodTable(self.ws, progress)
        self.half_b = np.sort(np.asarray(self.ws.half_b))
        self.export = self._export()
        if self.export is not None and \
                (self.export["meta"].get("rivals_error") is None) != (self.table.rivals_error is None):
            raise LiveMismatch(f"the export read the tuned rivals' records and this load did not, "
                               f"or the reverse ({self.table.rivals_error}); start the server "
                               "from the repository (demo/serve.py does) or rebuild the export")
        progress("matching fixed ef")
        self.matched = self._matched()
        self.session = _core.TimedSearch(self.ws.graph.core, self.k, self.grid[-1])
        progress("ready")

    def _export(self) -> dict | None:
        path = data_dir() / "demo" / f"{self.cfg.name}.json"
        if not path.exists():
            return None
        doc = json.loads(path.read_text())
        return {"meta": doc["meta"], "targets": doc["targets"],
                "queries": {q["test_index"]: q for q in doc["queries"]}}

    def _matched(self) -> dict[float, int | None]:
        """Matched fixed ef's list size per target, as the export places it; equal to the
        export's when there is one."""
        traces = self.ws.test.subset(self.half_b)
        out = {}
        for t in self.cfg.curve_targets:
            bb = self.table.entries[t]["budget_beam"]
            runs = {"budget_beam": run_rule(self.ws, self.table.specs["budget_beam"], bb.knob,
                                            self.half_b, traces)}
            block, _ = matched_fixed(self.ws, self.table.specs["fixed"], self.half_b, traces,
                                     runs, t, bb.in_range)
            size = block["list_size"] if bb.in_range else None
            if self.export is not None:
                theirs = self.export["targets"][f"{t}"]["fixed_matched"]["list_size"]
                if theirs != block["list_size"]:
                    raise LiveMismatch(f"matched fixed ef at {t}: L = {block['list_size']} "
                                       f"here, {theirs} in the export")
            out[t] = size
        return out

    def experiment_info(self) -> dict:
        targets = {}
        for t in self.cfg.curve_targets:
            targets[f"{t}"] = {"knobs": self.table.describe(t), "matched_list": self.matched[t],
                               "oracle": self.table.oracle[t],
                               "best_tuned": self.table.best_tuned(t)}
        return {"experiment": self.cfg.name, "half_b": len(self.half_b),
                "half_b_indices": self.half_b.tolist(), "k": self.k, "grid": list(self.grid),
                "export": self.export is not None, "rivals_error": self.table.rivals_error,
                "targets": targets}

    def _target(self, target) -> float:
        for t in self.cfg.curve_targets:
            if f"{t}" == f"{target}" or (isinstance(target, float) and t == target):
                return t
        raise KeyError(f"target {target} is not a curve target {list(self.cfg.curve_targets)}")

    def query(self, target, test_index: int, runs: int = MIN_RUNS) -> dict:
        t = self._target(target)
        if runs < MIN_RUNS:
            raise ValueError(f"at least {MIN_RUNS} timed runs per method")
        test_index = int(test_index)
        if test_index not in set(self.half_b.tolist()):
            raise KeyError(f"test query {test_index} is not a half-B query")
        ws, rows = self.ws, np.array([test_index])
        cached = ws.test.subset(rows)
        live = collect(ws.graph, ws.bundle.test[rows], ws.bundle.kth_test[rows], self.cfg.search,
                       threads=1, with_lists=True)
        for name in ("feats", "work", "recall", "list_recall", "list_work"):
            _same(f"trace {name}", getattr(live, name), getattr(cached, name))
        stops, plans = self._stops(t, rows, cached)
        per_horizon, best = horizon_scores(ws, live)
        bb = self.table.entries[t]["budget_beam"]
        codes = decisions(best, bb.knob, self.grid, np.array([stops["budget_beam"]["stop"]]))[0]
        hits = np.rint(live.list_recall[0, self.k:] * self.k).astype(np.int64)
        path = encode_path(hits, live.list_work[0, self.k:, 0], live.list_work[0, self.k:, 1],
                           self.k)
        ratio, shown_best = per_horizon[0].copy(), best[0].copy()
        ratio[-1], shown_best[-1] = np.nan, np.nan
        checkpoints = {"dist": live.work[0, :, 0].tolist(), "exp": live.work[0, :, 1].tolist(),
                       "hits": np.rint(live.recall[0] * self.k).astype(int).tolist(),
                       "ratio": [float32_text(r) for r in ratio],
                       "best": float32_text(shown_best)}
        matches_export = self._check_export(t, test_index, stops, codes, path, checkpoints)
        times = self._time(ws.bundle.test[rows], plans, stops, runs)
        probe = self._probe(ws.bundle.test[rows], plans, stops, cached)
        methods = {}
        for m in METHODS:
            e = self.table.entries[t].get(m)
            status = ("run" if m in stops else e.status if e is not None else
                      "Budget Beam is out of range: nothing to match" if m == "fixed_matched"
                      else "not run")
            methods[m] = {"status": status, "stop": stops.get(m),
                          "in_range": e.in_range if e is not None else m in stops,
                          "time": times.get(m)}
        return {"experiment": self.cfg.name, "target": t, "test_index": test_index,
                "path": path, "checkpoints": checkpoints, "decisions": codes, "price": bb.knob,
                "methods": methods, "runs": runs, "timing_note": TIMING_NOTE.format(runs=runs),
                "matches_export": matches_export, "checks": "live search equals the replay",
                "probe": probe}

    def _stops(self, t: float, rows: np.ndarray, cached: Traces) -> tuple[dict, dict]:
        """{method: stop entry} from the checked live search, and {method: (schedule,
        C++ policy or None)} to time."""
        stops, plans = {}, {}
        for m, e in self.table.runnable(t).items():
            spec = self.table.specs[e.curve]
            try:
                run = run_rule(self.ws, spec, e.knob, rows, cached)
            except RuntimeError as err:
                raise LiveMismatch(f"{m}: {err}") from err
            stops[m] = entry(run, 0)
            plans[m] = (e.curve, e.knob, spec.schedule(e.knob), spec.build(e.knob))
        size = self.matched[t]
        if size is not None:
            run = run_rule(self.ws, self.table.specs["fixed"], size, rows, cached)
            stops["fixed_matched"] = {**entry(run, 0), "calls": 0}
            plans["fixed_matched"] = ("fixed", size, [int(size)], None)
        stage = int(oracle_stops(cached, self.table.oracle[t]["price"])[0])
        size = self.grid[stage]
        run = run_rule(self.ws, self.table.specs["fixed"], size, rows, cached)
        if (run["ndist"][0], run["nexp"][0]) != (cached.ndist[0, stage], cached.nexp[0, stage]) \
                or np.float32(run["recall"][0]) != cached.recall[0, stage]:
            raise LiveMismatch("oracle: a plain search at its stop does not do the staged "
                               "trace's work")
        stops["oracle"] = {**entry(run, 0), "calls": 0}
        plans["oracle"] = ("fixed", size, [int(size)], None)
        return stops, plans

    def _check_export(self, t, test_index, stops, codes, path, checkpoints) -> bool | None:
        if self.export is None or test_index not in self.export["queries"]:
            return None
        q = self.export["queries"][test_index]
        key = f"{t}"
        for m, stored in q["rules"][key].items():
            if (stored is None) != (m not in stops) or (stored is not None and any(
                    stored[f] != stops[m][f] for f in ("stop", "dist", "exp", "recall", "calls"))):
                raise LiveMismatch(f"{m} at {t}: the live search and the export's precomputed "
                                   f"replay differ ({stops.get(m)} against {stored})")
        if q["decisions"][key] != codes:
            raise LiveMismatch(f"decisions at {t} differ from the export's")
        if q["path"] != path or q["checkpoints"] != checkpoints:
            raise LiveMismatch("the query's path or checkpoints differ from the export's")
        return True

    def _time(self, query: np.ndarray, plans: dict, stops: dict, runs: int) -> dict:
        query = np.ascontiguousarray(query, np.float32)
        keys = {}
        for m, (curve, knob, schedule, policy) in plans.items():
            keys.setdefault((curve, knob), (m, schedule, policy))
        order = list(keys)
        seconds: dict = {key: [] for key in order}
        for r in range(runs):
            shift = r % len(order)
            for key in order[shift:] + order[:shift]:
                m, schedule, policy = keys[key]
                out = self.session.run_pass(query, schedule, policy)
                if int(out["final_list"][0]) != stops[m]["stop"] or \
                        int(out["work"][0, 0]) != stops[m]["dist"]:
                    raise LiveMismatch(f"{m}: a timed run stopped elsewhere than the checked "
                                       "search")
                seconds[key].append(float(out["seconds"][0]))
        out = {}
        for m, (curve, knob, _, _) in plans.items():
            ms = np.asarray(seconds[curve, knob]) * 1e3
            out[m] = {"median_ms": float(np.median(ms)), "p10_ms": float(np.percentile(ms, 10)),
                      "p90_ms": float(np.percentile(ms, 90)), "runs": len(ms)}
        return out


    def _probe(self, query: np.ndarray, plans: dict, stops: dict, cached: Traces,
               runs: int = PROBE_RUNS) -> dict:
        """Cumulative time at each checkpoint, per method and for the plain staged search
        over the whole grid (the path), from the instrumented pass."""
        query = np.ascontiguousarray(query, np.float32)
        grid = [int(g) for g in self.grid]
        keys = {("path", None): (None, grid, None)}
        for m, (curve, knob, schedule, policy) in plans.items():
            keys.setdefault((curve, knob), (m, [int(s) for s in schedule], policy))
        order = list(keys)
        stages: dict = {}
        seconds: dict = {key: [] for key in order}
        for r in range(runs):
            shift = r % len(order)
            for key in order[shift:] + order[:shift]:
                m, schedule, policy = keys[key]
                out = self.session.run_instrumented_stages(query, schedule, policy)
                visited = out["stage"].tolist()
                if m is None:
                    if visited != list(range(len(grid))) or not np.array_equal(
                            out["stage_work"], cached.work[0].astype(np.uint32)):
                        raise LiveMismatch("the instrumented plain search left the cached "
                                           "trace's path")
                else:
                    if out["final_list"] != stops[m]["stop"] or out["ndist"] != stops[m]["dist"]:
                        raise LiveMismatch(f"{m}: an instrumented run stopped elsewhere than "
                                           "the checked search")
                    if schedule == grid and not np.array_equal(
                            out["stage_work"], cached.work[0, visited].astype(np.uint32)):
                        raise LiveMismatch(f"{m}: an instrumented run's checkpoints left the "
                                           "cached trace's path")
                if stages.setdefault(key, visited) != visited:
                    raise LiveMismatch("instrumented runs of one rule visited other checkpoints")
                seconds[key].append((out["seconds"], out["stage_seconds"]))

        def summary(key) -> dict:
            total = np.array([t for t, _ in seconds[key]]) * 1e6
            per = np.stack([s for _, s in seconds[key]]) * 1e6
            schedule = keys[key][1]
            return {"stage": stages[key], "list": [schedule[s] for s in stages[key]],
                    "stage_us": np.median(per, 0).tolist(), "total_us": float(np.median(total)),
                    "p10_us": float(np.percentile(total, 10)),
                    "p90_us": float(np.percentile(total, 90)), "runs": len(total)}

        path = summary(("path", None))
        path.update(dist=cached.work[0, :, 0].tolist(),
                    hits=np.rint(cached.recall[0] * self.k).astype(int).tolist())
        methods = {m: summary((curve, knob)) for m, (curve, knob, _, _) in plans.items()}
        return {"runs": runs, "note": PROBE_NOTE.format(runs=runs), "path": path,
                "methods": methods}


def load_timed(experiment: str, config: Path | None = None, progress=print) -> tuple[Live, float]:
    start = time.perf_counter()
    live = Live(experiment, config, progress)
    return live, time.perf_counter() - start
