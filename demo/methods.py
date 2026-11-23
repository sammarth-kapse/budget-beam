"""Every method the demo shows, at its half-A knob, per curve target.

Nothing is chosen here. The specs and the rows per target are the holdout step's
(`holdout.row_table`, `holdout_inputs.read_rivals`): the configured policies,
one_shot_cap256, one_shot at the cap the committed tuned_caps record chose for the
target, and one_shot_best, the committed tuned/best rule refitted by T1d's code
(default-grid rules only). Knobs are `calibrate` on half A, the inner-margin
procedure of every calibrated step. The oracle's price is the cheapest of the
offline step's prices reaching the target on half A.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from budget_beam.calibrate import calibrate
from budget_beam.experiments import holdout_inputs as HI
from budget_beam.experiments.holdout import row_table
from budget_beam.experiments.setup import Workspace
from budget_beam.experiments.tuned_caps import cap_spec
from budget_beam.policies import PolicySpec

from .rules import oracle_price
from .ssd import rules_view
from .wording import METHOD_NOTES  # noqa: F401 (re-exported)

# Display order; `fixed_matched` and `oracle` have no knob of their own here.
METHODS = ("fixed_matched", "budget_beam", "one_shot_best", "one_shot_chosen",
           "one_shot_cap256", "one_shot", "one_shot_staged", "recall_target", "patience",
           "fixed", "oracle")
TUNED = ("one_shot_cap256", "one_shot_chosen", "one_shot_best")
LABELS = {
    "fixed_matched": "fixed ef matched to Budget Beam's recall on all test queries",
    "fixed": "fixed ef at its half-A knob",
    "budget_beam": "Budget Beam (default configuration)",
    "one_shot": "one-shot (LAET-style)",
    "one_shot_staged": "one-shot, staged",
    "recall_target": "recall target (DARTH-style)",
    "patience": "patience",
    "one_shot_cap256": "one-shot, cap 256 (tuned)",
    "one_shot_chosen": "one-shot at its half-A cap for this target (tuned, tuned_caps)",
    "one_shot_best": "one_shot_best: R1's strongest one-shot (tuned, tuned/best)",
    "oracle": "oracle: sees the true recall (a bound, not a rule)",
}
# The Load Test page's methods (task B1), in the app's order (METHODS) with load control
# after Budget Beam; their screen labels are wording.LOADTEST_LABELS.
LOADTEST_METHODS = ("budget_beam", "budget_beam+load_control", "one_shot_chosen", "one_shot",
                    "fixed")
BEST_TUNED_RULE = ("the strongest tuned one-shot run at this target: one_shot_best where "
                   "its rule is on the default grid, else one_shot at its half-A cap, else "
                   "one_shot_cap256")


@dataclass
class Entry:
    """One method at one target: the spec to run (None if there is nothing to run)."""
    method: str
    curve: str | None
    status: str
    knob: float | None = None
    calibration: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)

    @property
    def in_range(self) -> bool:
        c = self.calibration
        return bool(c) and bool(c["reached"]) and bool(c["in_range"])


def half_a_knob(spec: PolicySpec, traces_a, target: float) -> tuple[float, dict]:
    cal = calibrate(spec, traces_a, target)
    knobs = spec.knobs()
    low = float(spec.outcome(traces_a, knobs[0]).recall.mean())
    high = float(spec.outcome(traces_a, knobs[-1]).recall.mean())
    return cal.knob, {"knob": spec.describe(cal.knob), "margin": cal.margin,
                      "reached": cal.reachable, "in_range": low <= target <= high,
                      "recall_range_half_a": [low, high]}


class MethodTable:
    """Specs, rows and half-A knobs for every curve target of one workspace."""

    def __init__(self, ws: Workspace, progress=print):
        self.ws, cfg = ws, ws.config
        # An SSD experiment's rules are its source's (same graph, traces, models: task K1-b)
        self.rules_from = cfg.graph_from if cfg.storage == "ssd" else cfg.name
        ws = rules_view(ws)
        traces_a = ws.test.subset(ws.half_a)
        self.rivals_error: str | None = None
        try:
            progress("refitting the tuned one-shot rules")
            rivals = HI.read_rivals(ws, traces_a)
            self.specs, rows = row_table(ws, rivals)
        except HI.HoldoutRefused as err:  # no committed rivals (e.g. a synthetic space)
            self.rivals_error = str(err).replace("holdout refused: ", "")
            self.specs = dict(ws.specs())
            self.specs["one_shot_cap256"] = cap_spec(ws, "one_shot", 256)
            rows = {t: {**{n: (n, {}) for n in cfg.policies},
                        "one_shot_cap256": ("one_shot_cap256", {"cap": 256}),
                        "one_shot_chosen": (None, {"read_status": self.rivals_error}),
                        "one_shot_best": (None, {"read_status": self.rivals_error})}
                    for t in cfg.curve_targets}
        missing = [m for m in ("fixed", "budget_beam") if m not in self.specs]
        if missing:
            raise ValueError(f"the config's policies leave out {missing}")
        progress("calibrating knobs on half A")
        cache: dict = {}
        self.entries: dict[float, dict[str, Entry]] = {}
        self.oracle: dict[float, dict] = {}
        for t in cfg.curve_targets:
            row = rows[t]
            out = {}
            for method in METHODS:
                if method in ("fixed_matched", "oracle"):
                    continue
                curve, facts = row.get(method, (None, {"read_status": "not configured"}))
                if curve is None:
                    status = facts.get("read_status", "not run").replace("not read",
                                                                          "not run live")
                    out[method] = Entry(method, None, status, facts=facts)
                    continue
                if (curve, t) not in cache:
                    cache[curve, t] = half_a_knob(self.specs[curve], traces_a, t)
                knob, cal = cache[curve, t]
                out[method] = Entry(method, curve, "run", knob, cal, facts)
            self.entries[t] = out
            price, reached = oracle_price(traces_a, t)
            self.oracle[t] = {"price": price, "reached_half_a": reached, "priced_in": "ndist"}

    def best_tuned(self, t: float) -> str:
        """`BEST_TUNED_RULE`: which tuned one-shot the screen marks by default."""
        for method in ("one_shot_best", "one_shot_chosen", "one_shot_cap256"):
            if self.entries[t][method].curve is not None:
                return method
        return "one_shot_cap256"

    def runnable(self, t: float) -> dict[str, Entry]:
        return {m: e for m, e in self.entries[t].items() if e.curve is not None}

    def describe(self, t: float) -> dict:
        """The target's knob block for the export and the server."""
        out = {}
        for method, e in self.entries[t].items():
            out[method] = {"curve": e.curve, "status": e.status, "facts": _plain(e.facts),
                           **e.calibration}
        return out


def _plain(facts: dict) -> dict:
    return {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
            for k, v in facts.items()}

