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
   recorded runs: each method's `runs` runs back to back after one discarded warm-up,
   the methods' block order rotated per query (`time_methods`). Each run is the same
   query again, so its data is in the CPU caches (warm), unlike the recorded runs'
   cold passes. Every timed run must end at the
   checked stop with the checked work;
4. for the app's time axis, runs the plain staged search over the whole grid and
   each method on the instrumented pass with a clock at every checkpoint
   (`TimedSearch.run_instrumented_stages`, cpp/src/probed_query.cpp; never the timed
   loop), each rule's `PROBE_RUNS` runs back to back after a warm-up, then each
   checkpoint of the path as its own run (`probe.py`). The plain search's work at every
   checkpoint must equal the cached trace's, and each method must stop where the
   checked search did. Its times are slower than the timed loop's (extra clocks)
   and are shown only as "live, this laptop".

Any mismatch raises `LiveMismatch`; the server then answers with the error, never
a number. Nothing is written anywhere.
"""
from __future__ import annotations

import hashlib
import itertools
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.experiments.setup import load_config
from budget_beam.policies import oracle_stops
from budget_beam.traces import Traces, collect

from .encode import encode_path, float32_text
from .export import decisions, entry
from .hits import ORDER, TIE_POLICY, attach_text, exact_reference, ranked
from .load import REPO, open_read_only
from .matched import matched_fixed
from .methods import METHODS, MethodTable
from .probe import (PROBE_RUNS, ProbeMismatch, block_order, on_ssd, probe, run_blocks,
                    timed_session)
from .rules import horizon_scores, run_rule
from .embedding import SIBLINGS
from .ssd import storage_block
from .text import TextStore
from .wording import MATCHED_NOTE, METHOD_NOTES, SSD_NOTE

MIN_RUNS = 100
_time_calls = itertools.count()  # rotates the methods' block order from one call to the next
METHOD_NOTE_FIELDS = {m: {"note": note} for m, note in METHOD_NOTES.items()}
PROBE_NOTE = ("live, this laptop: cumulative time at each checkpoint from the instrumented "
              "pass (TimedSearch.run_instrumented_stages: clocks at every checkpoint, never "
              "in the timed loop), median of {runs} runs of this query, each rule's runs back "
              "to back after one warm-up; the path last, each checkpoint timed as its own run "
              "(the plain search up to it); warm caches, not a quiet machine, a little slower "
              "than the timed loop")
TIMING_NOTE = ("live on this laptop: the same query searched {runs} times per method, "
               "each method's runs back to back after one warm-up, the methods' order rotated "
               "per query (TimedSearch.run_pass, the recorded runs' timed loop); warm "
               "caches, not a quiet machine; median and p10 / p90 in ms")


# An SSD experiment (task K1-b): both passes run on the SSD search (bb/ssd_timed_search.h).
SSD_TIMING_NOTE = ("live on this laptop: the same query searched {runs} times per method, "
                   "each method's runs back to back after one warm-up, on the SSD search "
                   "(SsdTimedSearch.run_pass, the K1 records' "
                   "timed loop: every expanded node read from the SSD file, uncached); warm "
                   "cache except the node file, which is read uncached from SSD; not a quiet "
                   "machine; median and p10 / p90 in ms")
SSD_PROBE_NOTE = ("live, this laptop: each method's whole-query time from the SSD search's "
                  "instrumented pass (SsdTimedSearch.run_instrumented_pass: no clock at each "
                  "checkpoint, so stage_us is null and the plain path is not probed), median "
                  "of {runs} runs of this query, each rule's runs back to back after one "
                  "warm-up; warm cache except the node "
                  "file, which is read uncached from SSD; not a quiet machine")

CUSTOM_MAX_CHARS = 1000
CUSTOM_NOTE = ("typed text, not a benchmark query: embedded on this laptop with the corpus "
               "recipe, searched live by every method at its half-A knob; the exact "
               "reference and recall are computed for this query by exact_topk over every "
               "base row; never part of the test-query results")


class LiveMismatch(RuntimeError):
    """The live search disagrees with the replay or the export: no number is given."""


class CustomUnavailable(RuntimeError):
    """Typed-text search cannot run here (no text recipe, package or cached model)."""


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
        if cfg.name in SIBLINGS:  # task UI-EB: another embedding, Results page only
            raise ValueError(f"{cfg.name} is shown on the Results page only (another "
                             "embedding); it is never loaded into the live engine")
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
        self.session = timed_session(self.ws, self.k, self.grid[-1])  # SSD on storage: ssd
        self.storage = storage_block(self.ws)
        self.timing_note = SSD_TIMING_NOTE if on_ssd(self.session) else TIMING_NOTE
        self.probe_note = SSD_PROBE_NOTE if on_ssd(self.session) else PROBE_NOTE
        self.text, self.text_status = self._text()
        self.embedder = None
        progress("ready")

    def _text(self) -> tuple[TextStore | None, str]:
        meta, name = self.ws.bundle.meta or {}, self.ws.bundle.name
        if not meta.get("query_prefix"):
            return None, "this corpus has no source text (vectors only); results show base-row ids"
        try:
            store = TextStore.open(name)
        except Exception as err:  # a file that is not verified gives no text, never wrong text
            return None, f"text file refused: {err}"
        if store is None:
            return None, (f"no text file; build it once with `PYTHONPATH=python "
                          f"./.venv/bin/python -m demo.text --bundle {name}`")
        return store, "available"

    def custom_status(self) -> dict:
        meta = self.ws.bundle.meta or {}
        if not (meta.get("model") and meta.get("query_prefix")):
            return {"status": "unavailable",
                    "reason": "no text recipe for this corpus (GIST1M is image descriptors)"}
        if importlib.util.find_spec("sentence_transformers") is None:
            return {"status": "unavailable",
                    "reason": "sentence-transformers is not installed in .venv"}
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(meta["model"], "config.json")
        except Exception as err:
            return {"status": "unavailable", "reason": f"cannot check the model cache: {err}"}
        if not isinstance(cached, str):
            return {"status": "unavailable",
                    "reason": f"{meta['model']} is not in the local Hugging Face cache (the "
                              "server never downloads)"}
        return {"status": "available", "model": meta["model"],
                "query_prefix": meta["query_prefix"],
                "note": "the model loads on the first typed query (offline, CPU)"}

    def capabilities(self) -> dict:
        extra = {"storage": self.storage} if self.storage else {}
        return {**extra, "held_out_ranked": True, "exact_reference": True, "walk": True,
                "text": ({"status": "available", **self.text.verification()} if self.text
                         else {"status": "unavailable", "reason": self.text_status}),
                "custom_text": self.custom_status(),
                "results": "results.<method> for every method run at the target; "
                           "default budget_beam",
                "namespaces": {"query": "test_index (test query) or text (custom)",
                               "result": "base_row (graph node id)"}}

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
                               "matched_note": MATCHED_NOTE,
                               "oracle": self.table.oracle[t],
                               "best_tuned": self.table.best_tuned(t)}
        extra = {"note": SSD_NOTE, "storage": self.storage} if self.storage else {}
        return {**extra, "experiment": self.cfg.name, "half_b": len(self.half_b),
                "half_b_indices": self.half_b.tolist(), "k": self.k, "grid": list(self.grid),
                "export": self.export is not None, "rivals_error": self.table.rivals_error,
                "capabilities": self.capabilities(), "targets": targets}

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
            raise KeyError(f"{test_index} is not one of the test queries (half B)")
        ws, rows = self.ws, np.array([test_index])
        cached = ws.test.subset(rows)
        live = collect(ws.graph, ws.bundle.test[rows], ws.bundle.kth_test[rows], self.cfg.search,
                       threads=1, with_lists=True)
        for name in ("feats", "work", "recall", "list_recall", "list_work"):
            _same(f"trace {name}", getattr(live, name), getattr(cached, name))
        stops, plans, lists = self._stops(t, rows, cached)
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
                          "time": times.get(m), **METHOD_NOTE_FIELDS.get(m, {})}
        # ranked lists, exact reference and text: after the timed runs, never inside them
        exact = exact_reference(ws.bundle.base, ws.bundle.test[test_index],
                                ws.bundle.gt_test[test_index], ws.bundle.kth_test[test_index],
                                "bundle ground truth (data/ground_truth.exact_topk over every "
                                "base row), recomputed distances")
        results = self._ranked(stops, lists, float(ws.bundle.kth_test[test_index]),
                               ws.bundle.gt_test[test_index])
        text = attach_text({**results, "exact": exact}, self.text, "base_row")
        query_text = (self.text.query(test_index) if self.text else None) or \
            {"status": "unavailable", "reason": self.text_status if not self.text else
             "no text for this test index"}
        return {**self._ssd_note(), "experiment": self.cfg.name, "target": t, "test_index": test_index,
                "identity": {"kind": "held_out", "experiment": self.cfg.name, "target": t,
                             "test_index": test_index, "population": "half_b",
                             "benchmark": True},
                "query_text": query_text,
                "path": path, "checkpoints": checkpoints, "decisions": codes, "price": bb.knob,
                "methods": methods, "runs": runs, "timing_note": self.timing_note.format(runs=runs),
                "matches_export": matches_export, "checks": "live search equals the replay",
                "probe": probe, "results": results, "result_default": "budget_beam",
                "exact": exact, "text": text,
                "ranking": {"order": ORDER, "tie_policy": TIE_POLICY, "k": self.k}}

    def _ssd_note(self) -> dict:
        return {"storage_note": SSD_NOTE} if self.storage else {}

    def _ranked(self, stops: dict, lists: dict, kth: float, exact_ids) -> dict:
        out = {}
        for m, (ids, dists) in lists.items():
            got = ranked(ids, dists, kth, self.k, exact_ids)
            if abs(got["recall"] - stops[m]["recall"]) > 1e-9:
                raise LiveMismatch(f"{m}: the ranked list's tie-aware recall {got['recall']} "
                                   f"is not the checked search's {stops[m]['recall']}")
            out[m] = {"method": m, "stop": stops[m]["stop"], **got}
        return out

    def _embed(self, text: str) -> np.ndarray:
        meta = self.ws.bundle.meta
        if self.embedder is None:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(meta["model"], device="cpu")
        vec = self.embedder.encode([meta["query_prefix"] + text], normalize_embeddings=True,
                                   convert_to_numpy=True)
        return np.ascontiguousarray(vec, np.float32)

    def typed(self, text) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, Traces]:
        """Typed text as a query: (normalised text, embedding (1, dim), exact k-th
        distance (1,), exact ids (1, k), live traces). Shared by `custom` and the walk."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        text = " ".join(text.split())
        if len(text) > CUSTOM_MAX_CHARS:
            raise ValueError(f"text longer than {CUSTOM_MAX_CHARS} characters")
        status = self.custom_status()
        if status["status"] != "available":
            raise CustomUnavailable(status["reason"])
        from budget_beam.data.ground_truth import exact_topk
        vec = self._embed(text)
        gt, kth = exact_topk(self.ws.bundle.base, vec, self.k)
        live = collect(self.ws.graph, vec, kth, self.cfg.search, threads=1, with_lists=True)
        return text, vec, kth, gt, live

    def typed_identity(self, t: float, text: str) -> dict:
        return {"kind": "custom", "experiment": self.cfg.name, "target": t, "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "benchmark": False, "population": None}

    def custom(self, target, text, runs: int = MIN_RUNS) -> dict:
        """Every method on typed text: same checked searches, timings and checkpoints as a
        held-out query, with the exact reference computed for this query."""
        t = self._target(target)
        if runs < MIN_RUNS:
            raise ValueError(f"at least {MIN_RUNS} timed runs per method")
        ws = self.ws
        text, vec, kth, gt, live = self.typed(text)
        stops, plans, lists = self._stops(t, np.array([0]), live, vec, kth)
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
        times = self._time(vec, plans, stops, runs)
        probe = self._probe(vec, plans, stops, live)
        methods = {}
        for m in METHODS:
            e = self.table.entries[t].get(m)
            status_m = ("run" if m in stops else e.status if e is not None else
                        "Budget Beam is out of range: nothing to match" if m == "fixed_matched"
                        else "not run")
            methods[m] = {"status": status_m, "stop": stops.get(m),
                          "in_range": e.in_range if e is not None else m in stops,
                          "time": times.get(m), **METHOD_NOTE_FIELDS.get(m, {})}
        exact = exact_reference(ws.bundle.base, vec[0], gt[0], float(kth[0]),
                                "exact_topk over every base row for this typed query")
        results = self._ranked(stops, lists, float(kth[0]), gt[0])
        text_status = attach_text({**results, "exact": exact}, self.text, "base_row")
        meta = ws.bundle.meta
        return {**self._ssd_note(), "experiment": self.cfg.name, "target": t, "test_index": None,
                "identity": self.typed_identity(t, text),
                "query_text": {"namespace": "typed", "text": text},
                "embedding": {"model": meta["model"], "query_prefix": meta["query_prefix"],
                              "normalized": True, "dtype": "float32", "device": "cpu",
                              "note": "the bundle's queries were embedded the same way and "
                                      "stored as float16 shards; typed queries stay float32"},
                "note": CUSTOM_NOTE,
                "path": path, "checkpoints": checkpoints, "decisions": codes, "price": bb.knob,
                "methods": methods, "runs": runs, "timing_note": self.timing_note.format(runs=runs),
                "matches_export": None,
                "checks": "live search equals the replay of this query's live traces",
                "probe": probe, "results": results, "result_default": "budget_beam",
                "exact": exact, "text": text_status,
                "ranking": {"order": ORDER, "tie_policy": TIE_POLICY, "k": self.k}}

    def _stops(self, t: float, rows: np.ndarray, cached: Traces, queries=None,
               kth=None) -> tuple[dict, dict, dict]:
        """{method: stop entry} from the checked live search, {method: (schedule, C++
        policy or None)} to time, and {method: (ids, dists)}, the search's own top-k."""
        stops, plans, lists = {}, {}, {}
        for m, e in self.table.runnable(t).items():
            spec = self.table.specs[e.curve]
            try:
                run = run_rule(self.ws, spec, e.knob, rows, cached, queries, kth)
            except RuntimeError as err:
                raise LiveMismatch(f"{m}: {err}") from err
            stops[m] = entry(run, 0)
            plans[m] = (e.curve, e.knob, spec.schedule(e.knob), spec.build(e.knob))
            lists[m] = (run["ids"][0], run["dists"][0])
        size = self.matched[t]
        if size is not None:
            run = run_rule(self.ws, self.table.specs["fixed"], size, rows, cached, queries, kth)
            stops["fixed_matched"] = {**entry(run, 0), "calls": 0}
            plans["fixed_matched"] = ("fixed", size, [int(size)], None)
            lists["fixed_matched"] = (run["ids"][0], run["dists"][0])
        stage = int(oracle_stops(cached, self.table.oracle[t]["price"])[0])
        size = self.grid[stage]
        run = run_rule(self.ws, self.table.specs["fixed"], size, rows, cached, queries, kth)
        if (run["ndist"][0], run["nexp"][0]) != (cached.ndist[0, stage], cached.nexp[0, stage]) \
                or np.float32(run["recall"][0]) != cached.recall[0, stage]:
            raise LiveMismatch("oracle: a plain search at its stop does not do the staged "
                               "trace's work")
        stops["oracle"] = {**entry(run, 0), "calls": 0}
        plans["oracle"] = ("fixed", size, [int(size)], None)
        lists["oracle"] = (run["ids"][0], run["dists"][0])
        return stops, plans, lists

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
        return time_methods(self.session, query, plans, stops, runs)

    def _probe(self, query: np.ndarray, plans: dict, stops: dict, cached: Traces,
               runs: int = PROBE_RUNS) -> dict:
        """Cumulative time at each checkpoint, per method and for the plain staged search
        over the whole grid (the path), from the instrumented pass (`probe.py`)."""
        try:
            got = probe(self.session, self.grid, query, plans, stops, cached.work[0], runs)
        except ProbeMismatch as err:
            raise LiveMismatch(str(err)) from err
        if got["path"] is not None:
            got["path"].update(dist=cached.work[0, :, 0].tolist(),
                               hits=np.rint(cached.recall[0] * self.k).astype(int).tolist())
        out = {"runs": runs, "note": self.probe_note.format(runs=runs), **got}
        if self.storage:
            out["storage_note"] = SSD_NOTE
        return out


def time_methods(session, query: np.ndarray, plans: dict, stops: dict, runs: int,
                 shift: int | None = None) -> dict:
    """Each method's `runs` timed runs (`run_pass`, the recorded runs' timed loop) back to back
    after one discarded warm-up, as in the record timing; the methods' block order rotates
    from one call to the next. Every run, warm-ups included, must end at the checked stop."""
    query = np.ascontiguousarray(query, np.float32)
    keys = {}
    for m, (curve, knob, schedule, policy) in plans.items():
        keys.setdefault((curve, knob), (m, schedule, policy))
    shift = next(_time_calls) if shift is None else shift

    def one(key):
        m, schedule, policy = keys[key]
        out = session.run_pass(query, schedule, policy)
        if int(out["final_list"][0]) != stops[m]["stop"] or \
                int(out["work"][0, 0]) != stops[m]["dist"]:
            raise LiveMismatch(f"{m}: a timed run stopped elsewhere than the checked search")
        return float(out["seconds"][0])
    seconds = run_blocks(block_order(list(keys), shift), runs, one)
    out = {}
    for m, (curve, knob, _, _) in plans.items():
        ms = np.asarray(seconds[curve, knob]) * 1e3
        out[m] = {"median_ms": float(np.median(ms)), "p10_ms": float(np.percentile(ms, 10)),
                  "p90_ms": float(np.percentile(ms, 90)), "runs": len(ms)}
    return out


def load_timed(experiment: str, config: Path | None = None, progress=print) -> tuple[Live, float]:
    start = time.perf_counter()
    live = Live(experiment, config, progress)
    return live, time.perf_counter() - start
