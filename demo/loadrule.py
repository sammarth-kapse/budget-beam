"""When a load-test run counts as overloaded (task B2): one rule for new runs
(demo/loadmeasure.py) and for the page view of stored runs (demo/loadview.py), which
re-derives it from each run's stored thirds and service mean. Imports nothing heavy.

Version 1 (the B1 runs as stored) had the queue-growth test alone, so a last third of a
few microseconds over a first third of one could trip it. Version 2 also needs the last
third's mean wait above the run's mean service time.
"""
from __future__ import annotations

OVERLOAD_THROUGHPUT = 0.98  # achieved / offered below this: overloaded
OVERLOAD_QUEUE_GROWTH = 2.0  # last third's mean queue wait over the first third's
OVERLOAD_RULE_VERSION = 2
OVERLOAD_RULE = ("overloaded when the achieved throughput is below "
                 f"{OVERLOAD_THROUGHPUT:g} of the offered rate, or when the last third's mean "
                 f"queue wait is above both {OVERLOAD_QUEUE_GROWTH:g}x the first third's and "
                 "the run's mean service time")


def overload(throughput: float, rate: float, first: float | None, last: float | None,
             service_mean: float) -> tuple[bool, list[str]]:
    """(flag, reasons) of OVERLOAD_RULE; queue waits and service in the same unit (ms)."""
    slow = throughput < OVERLOAD_THROUGHPUT * rate
    growing = (first is not None and last is not None and
               last > OVERLOAD_QUEUE_GROWTH * first and last > service_mean)
    return bool(slow or growing), \
        ([f"throughput below {OVERLOAD_THROUGHPUT:g} of the offered rate"] if slow else []) + \
        ([f"mean queue wait in the last third over {OVERLOAD_QUEUE_GROWTH:g}x the first "
          "third's and over the mean service time (the queue keeps growing)"] if growing else [])
