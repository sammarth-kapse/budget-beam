"""The search walk for Live Search (round 2, Step 2): which graph nodes each method
expanded, in order, for one query, and a shared 2D picture of them.

For a loaded experiment (`demo.live.Live`), a target, a query (a test index or typed
text) and a list of methods, every method is first run by the checked live search
(`Live._stops`: `_core.search`, equal to the replay of the query's traces), then once
more by `_core.walk`, which runs the same search (`run_query`, untimed) with every
expansion logged. The walk's stop, work and top-k must equal the checked search's, or
`LiveMismatch` is raised (the server answers 422). Nothing is timed, stored or written:
the walk is made on demand for the query asked.

Per method: each expansion {step, node, distance, dist_so_far, hits_so_far, stage,
phase, discovered_by}, the stages' ends, the stop, the method's own top-k and the
exact top-k. `discovered_by` is the earliest earlier-expanded node whose bottom-layer
neighbour list holds the node: the expansion that first scored it (null for the entry
node). Edges are the bottom-layer edges between shown nodes; coordinates come from one
PCA fitted on every shown node's vector (`project`).
"""
from __future__ import annotations

import numpy as np

from budget_beam import _core
from budget_beam.metrics import recall_limit

from .hits import ORDER, TIE_POLICY, exact_reference, ranked
from .live import Live, LiveMismatch
from .methods import LABELS, METHODS
from .wording import METHOD_NOTES

SCHEMA = "bb.walk/1"
DEFAULT_METHODS = ("budget_beam", "fixed_matched")
DRAW_LIMIT = 3000
PROJECTION = "a 2D projection, distances are not to scale"
PROJECTION_RULE = ("PCA fitted on the vectors of every shown node (all methods' expanded "
                   "nodes, their top-k and the exact top-k), centred on their mean, float64 "
                   "SVD; each axis's sign makes its largest-magnitude loading positive (ties: "
                   "lowest dimension); the query is projected with the same axes")
SHOWN = "every node any requested method expanded, plus each method's top-k and the exact top-k"
EDGES = ("directed bottom-layer edges u -> v (v in u's neighbour list) with both ends shown; "
         "upper HNSW layers are not drawn (their descent's distances are in start.dist)")
STEP_FIELDS = ("step: 1-based expansion order; distance: squared L2 to the query (float32, "
               "the core's); dist_so_far / hits_so_far: distance computations and top-k hits "
               "(tie-aware, metrics.recall_limit) after this expansion; stage: grid index of "
               "the stage that made it, null in a one-shot finish (phase 'finish')")


def parse_methods(methods) -> list[str]:
    """A comma-separated string or a list of method ids, in order, without repeats."""
    if methods is None or methods == "":
        return list(DEFAULT_METHODS)
    names = methods.split(",") if isinstance(methods, str) else list(methods)
    out = []
    for name in (str(n).strip() for n in names):
        if name not in METHODS:
            raise ValueError(f"unknown method {name!r}; one of {list(METHODS)}")
        if name not in out:
            out.append(name)
    if not out:
        raise ValueError("no method given")
    return out


def project(vectors: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    """2D coordinates of `vectors` and `query` from one PCA fitted on `vectors`, with
    deterministic signs (PROJECTION_RULE), and the share of variance each axis holds."""
    x = np.asarray(vectors, np.float64)
    mean = x.mean(0)
    _, sing, vt = np.linalg.svd(x - mean, full_matrices=False)
    axes = np.zeros((2, x.shape[1]))
    for i in range(min(2, len(vt))):
        a = vt[i]
        if a[np.argmax(np.abs(a))] < 0:  # argmax takes the lowest index on ties
            a = -a
        axes[i] = a
    total = float((sing ** 2).sum())
    share = [float(sing[i] ** 2 / total) if total > 0 and i < len(sing) else 0.0
             for i in range(2)]
    return (x - mean) @ axes.T, (np.asarray(query, np.float64).ravel() - mean) @ axes.T, share


def discovered_by(order: np.ndarray, adj: np.ndarray) -> list[int | None]:
    """For each expanded node, the first earlier expanded node listing it (null for the
    first, the entry)."""
    first: dict[int, int] = {}
    out: list[int | None] = []
    for t, u in enumerate(order.tolist()):
        if t == 0:
            out.append(None)
        elif u in first:
            out.append(first[u])
        else:
            raise LiveMismatch(f"node {u} was expanded at step {t + 1} but no earlier "
                               "expanded node lists it")
        for v in adj[u]:
            if v >= 0:
                first.setdefault(int(v), u)
    return out


class Walker:
    """Search walks on one loaded experiment."""

    def __init__(self, live: Live):
        self.live = live

    def walk(self, target, methods=None, test_index: int | None = None,
             text: str | None = None) -> dict:
        live, ws = self.live, self.live.ws
        t, wanted = live._target(target), parse_methods(methods)
        if (test_index is None) == (text is None):
            raise ValueError("give a test index or a text, not both")
        if test_index is not None:
            test_index = int(test_index)
            if test_index not in set(live.half_b.tolist()):
                raise KeyError(f"{test_index} is not one of the test queries")
            rows = np.array([test_index])
            vec = np.ascontiguousarray(ws.bundle.test[rows], np.float32)
            kth, gt = float(ws.bundle.kth_test[test_index]), ws.bundle.gt_test[test_index]
            stops, plans, lists = live._stops(t, rows, ws.test.subset(rows))
            identity = {"kind": "held_out", "experiment": live.cfg.name, "target": t,
                        "test_index": test_index, "population": "half_b", "benchmark": True}
            query_text = (live.text.query(test_index) if live.text else None) or \
                {"status": "unavailable", "reason": live.text_status if not live.text else
                 "no text for this test index"}
            source = ("bundle ground truth (data/ground_truth.exact_topk over every base "
                      "row), recomputed distances")
        else:
            text, vec, kth_arr, gt_arr, traces = live.typed(text)
            kth, gt = float(kth_arr[0]), gt_arr[0]
            stops, plans, lists = live._stops(t, np.array([0]), traces, vec, kth_arr)
            identity = live.typed_identity(t, text)
            query_text = {"namespace": "typed", "text": text}
            source = "exact_topk over every base row for this typed query"
        limit = float(recall_limit(np.array([kth], np.float32))[0])
        exact = exact_reference(ws.bundle.base, vec[0], gt, kth, source)
        exact_ids = np.asarray(gt)
        out, shown = {}, [int(i) for i in exact_ids]
        for m in wanted:
            if m not in plans:
                out[m] = self._absent(t, m)
                continue
            got = self._one(m, plans[m], stops[m], lists[m], vec[0], limit, kth, exact_ids)
            out[m] = got
            shown += [e["node"] for e in got["expansions"]]
            shown += [r["id"] for r in got["topk"]["list"]]
        nodes = np.array(sorted(set(shown)), np.int64)
        xy, qxy, share = project(ws.graph.vectors[nodes], vec[0])
        rank = {int(i): r + 1 for r, i in enumerate(e["id"] for e in exact["list"])}
        over = [m for m, got in out.items() if got.get("over_draw_limit")]
        return {"schema": SCHEMA, "experiment": live.cfg.name, "target": t,
                "identity": identity, "query_text": query_text, "k": live.k,
                "graph": {"kind": ws.graph.kind, "layer": "bottom"},
                "methods_requested": wanted, "methods": out,
                "exact": exact,
                "nodes": [{"id": int(n), "x": float(p[0]), "y": float(p[1]),
                           "exact_rank": rank.get(int(n))} for n, p in zip(nodes, xy)],
                "query": {"x": float(qxy[0]), "y": float(qxy[1])},
                "edges": self._edges(nodes),
                "projection": {"label": PROJECTION, "method": PROJECTION_RULE,
                               "fitted_on": len(nodes), "variance_share": share},
                "draw_limit": {"limit": DRAW_LIMIT, "over": over,
                               "note": (f"{', '.join(over)} expanded more than {DRAW_LIMIT:,} "
                                        "nodes; every node is kept" if over else
                                        f"no method expanded more than {DRAW_LIMIT:,} nodes")},
                "fields": {"steps": STEP_FIELDS, "shown": SHOWN, "edges": EDGES},
                "ranking": {"order": ORDER, "tie_policy": TIE_POLICY, "k": live.k},
                "checks": "every walk's stop, work and top-k equal the checked live search "
                          "(_core.search, equal to the replay)"}

    def _absent(self, t: float, m: str) -> dict:
        e = self.live.table.entries[t].get(m)
        status = (e.status if e is not None else
                  "Budget Beam is out of range: nothing to match" if m == "fixed_matched"
                  else "not run")
        return {"method": m, "label": LABELS[m], "status": status, "expansions": None,
                **({"note": METHOD_NOTES[m]} if m in METHOD_NOTES else {})}

    def _one(self, m: str, plan, stop: dict, top: tuple, query: np.ndarray, limit: float,
             kth: float, exact_ids: np.ndarray) -> dict:
        curve, knob, schedule, policy = plan
        w = _core.walk(self.live.ws.graph.core, query, schedule, policy, self.live.k, limit)
        ids, dists = top
        if (int(w["final_list"]) != stop["stop"] or int(w["work"][0]) != stop["dist"]
                or int(w["work"][1]) != stop["exp"] or not np.array_equal(w["ids"], ids)
                or not np.array_equal(w["dists"], dists)):
            raise LiveMismatch(f"{m}: the walk's stop or top-k differs from the checked "
                               "search")
        order = np.asarray(w["expanded_ids"], np.int64)
        parents = discovered_by(order, self.live.ws.graph.adj)
        ndist, hits, stage = w["ndist"], w["hits"], w["stage"]
        steps = [{"step": i + 1, "node": int(order[i]),
                  "distance": float(w["expanded_dists"][i]),
                  "dist_so_far": int(ndist[i + 1]), "hits_so_far": int(hits[i + 1]),
                  "stage": None if stage[i] < 0 else int(stage[i]),
                  "phase": "finish" if stage[i] < 0 else "stage",
                  "discovered_by": parents[i]} for i in range(len(order))]
        stop_stage = int(w["stop_stage"])
        stages = [{"stage": s, "list_size": int(schedule[s]), "steps_end": int(end),
                   "dist_end": int(ndist[end]), "hits_end": int(hits[end])}
                  for s, end in enumerate(w["stage_end"][:stop_stage + 1].tolist())]
        finished = int(w["final_list"]) > int(schedule[stop_stage])
        got = ranked(w["ids"], w["dists"], kth, self.live.k, exact_ids)
        if abs(got["recall"] - stop["recall"]) > 1e-9 or got["hits"] != int(hits[-1]):
            raise LiveMismatch(f"{m}: the walk's hits differ from the checked search's")
        n = len(order)
        return {"method": m, "label": LABELS[m], "status": "run",
                **({"note": METHOD_NOTES[m]} if m in METHOD_NOTES else {}),
                "rule": {"curve": curve, "knob": float(knob), "schedule": list(schedule)},
                "start": {"dist": int(ndist[0]), "hits": int(hits[0]),
                          "entry": int(order[0]) if n else None},
                "stop": {"final_list": int(w["final_list"]), "stop_stage": stop_stage,
                         "dist": int(w["work"][0]), "exp": int(w["work"][1]),
                         "recall": stop["recall"], "calls": stop["calls"],
                         "n_checks": int(w["n_checks"])},
                "stages": stages,
                "finish": ({"list_size": int(w["final_list"]),
                            "from_step": int(w["stage_end"][stop_stage]) + 1}
                           if finished else None),
                "n_expanded": n, "over_draw_limit": n > DRAW_LIMIT,
                "expansions": steps, "topk": got}

    def _edges(self, nodes: np.ndarray) -> list[list[int]]:
        adj = self.live.ws.graph.adj[nodes]
        keep = np.isin(adj, nodes) & (adj >= 0)
        rows, cols = np.nonzero(keep)
        return [[int(nodes[r]), int(adj[r, c])] for r, c in zip(rows, cols)]
