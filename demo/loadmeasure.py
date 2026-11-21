"""One load-test run (task B1): serve the requests, read recall from the returned ids,
check live against replay, and the run's measures. The measures are computed from exactly
the arrays saved in requests_<n>.npz, so they recompute from the file.

Latency is finish - scheduled arrival (open loop) or finish - send (closed loop), so time
in the queue counts; service is finish - start; queue wait is latency - service.
"""
from __future__ import annotations

import numpy as np

from budget_beam import _core
from budget_beam.experiments.setup import Workspace
from budget_beam.metrics import tie_aware_recall
from budget_beam.policies import StagedPolicy

from .loadplan import CAPACITY_N, CAPACITY_SEED, Method, Plan
from .loadview import MEASURES  # noqa: F401 (the shared measure names)
from .rules import run_rule

QUANTILES = np.linspace(0.0, 1.0, 101)
OVERLOAD_THROUGHPUT = 0.98  # achieved / offered below this: overloaded
OVERLOAD_QUEUE_GROWTH = 2.0  # last third's mean queue wait over the first third's
CLOSED_NULL = {"rate_per_s": "not run: closed loop has no timetable (users send when their "
                             "answer returns)",
               "overloaded": "not run: in a closed loop the queue cannot outgrow the users"}


class CheckFailed(RuntimeError):
    """A run broke a check; the run stops and stays incomplete."""


class Served:
    """Half-B queries, their exact k-th distances, and each method's checked answers."""

    def __init__(self, ws: Workspace):
        self.ws, self.k = ws, ws.config.k
        self.queries = np.ascontiguousarray(ws.bundle.test[ws.half_b], np.float32)
        self.kth = np.asarray(ws.bundle.kth_test[ws.half_b], np.float32)
        self.traces = ws.test.subset(ws.half_b)
        self.expected: dict[str, dict] = {}

    def check_method(self, m: Method) -> dict:
        """The untimed live search at m's knob, checked against the replay of the cached
        traces (`rules.run_rule`: stop list, work and recall), with the replay's stop stage
        and hits: what every served request of m must return."""
        live = run_rule(self.ws, m.spec, m.knob, self.ws.half_b, self.traces)
        stage = (m.spec.stops(self.traces, m.knob) if isinstance(m.spec, StagedPolicy)
                 else np.zeros(len(self.traces), np.int64))
        hits = np.rint(m.spec.outcome(self.traces, m.knob).recall * self.k).astype(np.int64)
        got = tie_aware_recall(np.asarray(live["dists"], np.float32), self.kth) * self.k
        if not np.array_equal(np.rint(got).astype(np.int64), hits):
            raise CheckFailed(f"{m.id}: the untimed search's hits differ from the replay's")
        return {"stage": stage.astype(np.int32), "final_list": live["stop"].astype(np.int32),
                "hits": hits, "ids": np.asarray(live["ids"], np.int32)}

    def hits(self, which: np.ndarray, ids: np.ndarray, threads: int) -> np.ndarray:
        """Tie-aware hits of each returned answer, from the kernel's own distances."""
        dists = _core.answer_distances(self.ws.graph.core, self.queries, which, ids, threads)
        return np.rint(tie_aware_recall(dists, self.kth[which]) * self.k).astype(np.uint8)


def capacity(served: Served, m: Method, workers: int) -> float:
    """Requests per second with every request released at once and all workers busy (as
    experiments/loaded.py::_saturated_throughput, with the method's load gain)."""
    which = np.random.default_rng(CAPACITY_SEED).integers(
        0, len(served.queries), CAPACITY_N).astype(np.int32)
    schedule, policy = m.schedule_policy()
    out = _core.serve(served.ws.graph.core, served.queries, which, np.zeros(CAPACITY_N),
                      schedule, policy, served.k, workers, m.load_gain)
    return CAPACITY_N / float(out["latency"].max())


def serve_open(served: Served, m: Method, which, arrival, plan: Plan) -> tuple[dict, dict]:
    schedule, policy = m.schedule_policy()
    out = _core.serve(served.ws.graph.core, served.queries, which, arrival, schedule, policy,
                      served.k, plan.workers, m.load_gain)
    arrays = {"arrival": arrival.astype(np.float64),
              "latency": out["latency"].astype(np.float32),
              "service": out["service"].astype(np.float32), "query_index": which,
              "stop_stage": out["stop_stage"].astype(np.int16),
              "hits": served.hits(which, out["ids"], plan.workers)}
    return arrays, out


def serve_closed(served: Served, m: Method, which, clients: int, plan: Plan
                 ) -> tuple[dict, dict]:
    schedule, policy = m.schedule_policy()
    out = _core.serve_closed(served.ws.graph.core, served.queries, which, schedule, policy,
                             served.k, plan.workers, clients, m.load_gain,
                             plan.warmup + plan.closed_seconds)
    n = int(out["n_sent"])
    out = {key: (v[:n] if isinstance(v, np.ndarray) else v) for key, v in out.items()}
    arrays = {"arrival": out["send"], "latency": (out["finish"] - out["send"]).astype(np.float32),
              "service": (out["finish"] - out["start"]).astype(np.float32),
              "query_index": which[:n], "stop_stage": out["stop_stage"].astype(np.int16),
              "final_list": out["final_list"].astype(np.int32),
              "client": out["client"].astype(np.int16),
              "hits": served.hits(which[:n], out["ids"], plan.workers)}
    return arrays, out


def window(plan: Plan, kind: str) -> tuple[float, float]:
    return plan.warmup, plan.warmup + (plan.seconds if kind == "open_loop" else
                                       plan.closed_seconds)


def measures(arrays: dict, kind: str, lo: float, hi: float, k: int,
             rate: float | None) -> tuple[dict, dict, list]:
    """(measures, reasons for null measures, latency quantiles in ms) of one run's
    requests counted in the window [lo, hi): arrival (open) or send (closed) inside it."""
    arrival = arrays["arrival"]
    latency = arrays["latency"].astype(np.float64)
    service = arrays["service"].astype(np.float64)
    counted = (arrival >= lo) & (arrival < hi)
    if not counted.any():
        raise CheckFailed("no request was counted in the measured window")
    lat, svc = latency[counted] * 1e3, service[counted] * 1e3
    wait = lat - svc
    done = arrival + latency
    seconds = hi - lo
    hits = arrays["hits"][counted].astype(np.int64)
    fixed = arrays["fixed_hits"][counted].astype(np.int64)
    out = {"rate_per_s": rate, "throughput_per_s": float(((done >= lo) & (done < hi)).sum()
                                                         / seconds),
           "latency_ms_mean": float(lat.mean()), "latency_ms_p50": float(np.percentile(lat, 50)),
           "latency_ms_p95": float(np.percentile(lat, 95)),
           "latency_ms_p99": float(np.percentile(lat, 99)),
           "latency_ms_p999": float(np.percentile(lat, 99.9)), "latency_ms_max": float(lat.max()),
           "service_ms_mean": float(svc.mean()), "service_ms_p99": float(np.percentile(svc, 99)),
           "queue_wait_ms_mean": float(wait.mean()),
           "queue_wait_ms_p99": float(np.percentile(wait, 99)),
           "recall_mean": float(hits.sum() / (k * len(hits))),
           "recall_gap_vs_fixed": float((hits.sum() - fixed.sum()) / (k * len(hits))),
           "n_requests": int(len(arrival)), "n_counted": int(counted.sum()),
           "window_seconds": seconds}
    reasons = {}
    a = arrival[counted]
    first, last = a < lo + seconds / 3, a >= lo + 2 * seconds / 3
    out["queue_wait_ms_first_third"] = float(wait[first].mean()) if first.any() else None
    out["queue_wait_ms_last_third"] = float(wait[last].mean()) if last.any() else None
    if kind == "open_loop":
        slow = out["throughput_per_s"] < OVERLOAD_THROUGHPUT * rate
        growing = (out["queue_wait_ms_first_third"] is not None and
                   out["queue_wait_ms_last_third"] is not None and
                   out["queue_wait_ms_last_third"] > OVERLOAD_QUEUE_GROWTH *
                   out["queue_wait_ms_first_third"])
        out["overloaded"] = bool(slow or growing)
        out["overloaded_because"] = ([f"throughput below {OVERLOAD_THROUGHPUT:g} of the offered "
                                      "rate"] if slow else []) + \
            ([f"mean queue wait in the last third over {OVERLOAD_QUEUE_GROWTH:g}x the first "
              "third's (the queue keeps growing)"] if growing else [])
    else:
        out["rate_per_s"] = out["overloaded"] = None
        reasons.update(CLOSED_NULL)
    quantiles = [round(float(q), 4) for q in np.quantile(lat, QUANTILES)]
    return out, reasons, quantiles


def check_run(arrays: dict, raw: dict, kind: str, expected: dict | None, n_plan: int,
              clients: int | None) -> dict:
    """Step 8: live equals replay (methods without load control), every request answered
    once, counts add up; closed loop: never more requests in flight than users."""
    which, n = arrays["query_index"], len(arrays["query_index"])
    latency, service = arrays["latency"], arrays["service"]
    done = {}
    if not (np.all(np.isfinite(latency)) and np.all(service > 0) and
            np.all(latency >= service - 1e-6)):
        raise CheckFailed("every request answered once: a request has no finish time, or "
                          "finished before it started")
    if kind == "open_loop":
        if n != n_plan:
            raise CheckFailed(f"counts add up: {n} answers for {n_plan} planned requests")
    else:
        send, start, finish = raw["send"], raw["start"], raw["finish"]
        if n == n_plan:
            raise CheckFailed("counts add up: the closed-loop request plan ran out before the "
                              "window ended")
        if not (np.all(send >= 0) and np.all(start >= send) and np.all(finish >= start)):
            raise CheckFailed("every request answered once: send <= start <= finish fails")
        client = raw["client"]
        if client.min() < 0 or client.max() >= clients:
            raise CheckFailed("every request answered once: a request has no user")
        times = np.r_[send, finish]
        step = np.r_[np.ones(n, np.int64), -np.ones(n, np.int64)]
        order = np.lexsort((step, times))  # at a tie the answer returns before the next send
        in_flight = int(np.cumsum(step[order]).max())
        if in_flight > clients:
            raise CheckFailed(f"requests in flight: {in_flight} > {clients} users")
        done["max_in_flight"] = in_flight
    done["answered_once"] = n
    if expected is None:
        done["live_equals_replay"] = "not applicable: load control changes the stop with the queue"
        return done
    if not np.array_equal(arrays["stop_stage"], expected["stage"][which]):
        raise CheckFailed("live equals replay: a request's stop stage differs from the cached "
                          "trace's")
    if not np.array_equal(arrays["hits"].astype(np.int64), expected["hits"][which]):
        raise CheckFailed("live equals replay: a request's hits from its returned ids differ "
                          "from the cached trace's at its stop")
    if not np.array_equal(raw["ids"], expected["ids"][which]):
        raise CheckFailed("live equals replay: a request's returned ids differ from the "
                          "checked search's")
    if "final_list" in arrays and not np.array_equal(arrays["final_list"],
                                                     expected["final_list"][which]):
        raise CheckFailed("live equals replay: a request's final list size differs from the "
                          "replay's")
    done["live_equals_replay"] = "equal: stop stage, hits and ids of every request"
    return done
