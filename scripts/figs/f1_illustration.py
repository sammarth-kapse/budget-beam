"""F1: one test query's search on msmarco1m at 0.95 -- an illustration, not a record.

No committed record holds per-query paths, so this reads the experiment's cached traces
($BUDGET_BEAM_DATA/msmarco1m, read-only through demo.load.open_read_only) and replays the
rules offline: each rule's knob is set on half A as the demo export sets it
(demo.methods.half_a_knob; the oracle by demo.rules.oracle_price), stops come from the
policies' own replay, Budget Beam's scores from the C++ policy (demo.rules.horizon_scores).
Nothing is timed. Its numbers stay out of report/numbers.json.

Query rule (fixed before drawing): among test queries where Budget Beam and fixed ef reach
the same recall, the one whose distance saving over fixed ef (fixed's distances minus
Budget Beam's) is the median; ties go to the smaller test index."""
from __future__ import annotations

import numpy as np

from . import common as C

ID = "F1"
TARGET = 0.95
CAPTION = ("Illustration, not a record: test query #{q} on MS MARCO 1M (HNSW) at the "
           "rules' knobs for 0.95 mean recall, chosen by a rule fixed beforehand (the "
           "median distance saving over fixed ef among queries where both reach the same "
           "recall). Top: recall@10 against distances as a plain search's list grows, with "
           "where each rule stops. Bottom: Budget Beam's predicted recall gain per extra "
           "distance at each checkpoint (best horizon, the C++ policy's score) against its "
           "one price; it stops at the first checkpoint below the price. Replayed offline "
           "from cached traces; nothing timed.")


def compute():
    from budget_beam.experiments.setup import load_config
    from demo.load import open_read_only
    from demo.methods import half_a_knob
    from demo.rules import horizon_scores, oracle_price, oracle_rule
    cfg = load_config(C.REPO / "configs" / "msmarco1m.yaml")
    ws, _ = open_read_only(cfg)
    specs = ws.specs()
    traces_a = ws.test.subset(ws.half_a)
    rows = np.sort(np.asarray(ws.half_b))
    traces = ws.test.subset(rows)
    out = {}
    for name in ("fixed", "budget_beam", "one_shot"):
        spec = specs[name]
        knob, _ = half_a_knob(spec, traces_a, TARGET)
        o = spec.outcome(traces, knob)
        out[name] = {"knob": knob, "stop": spec.stop_lists(traces, knob),
                     "ndist": np.asarray(o.ndist), "recall": np.asarray(o.recall)}
    price, _ = oracle_price(traces_a, TARGET)
    orc = oracle_rule(ws, traces, price)
    out["oracle"] = {"stop": orc["stop"], "ndist": orc["ndist"], "recall": orc["recall"]}
    bb, fx = out["budget_beam"], out["fixed"]
    same = np.flatnonzero(np.isclose(bb["recall"], fx["recall"]))
    saving = fx["ndist"][same] - bb["ndist"][same]
    med = np.median(saving)
    pick = same[np.lexsort((rows[same], np.abs(saving - med)))[0]]
    _, best = horizon_scores(ws, traces.subset(np.array([pick])))
    k = cfg.k
    return {"q": int(rows[pick]), "grid": list(cfg.grid), "price": float(bb["knob"]),
            "path_recall": traces.list_recall[pick, k:].astype(float),
            "path_dist": traces.list_work[pick, k:, 0].astype(float),
            "check_dist": traces.work[pick, :, 0].astype(float),
            "check_recall": traces.recall[pick].astype(float),
            "scores": best[0].astype(float),
            "stops": {m: (float(out[m]["ndist"][pick]), float(out[m]["recall"][pick]),
                          int(out[m]["stop"][pick])) for m in out}}


def draw(plt, d):
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True,
                               height_ratios=[1.4, 1])
    a.plot(d["path_dist"], d["path_recall"], color="#999999", lw=1.0,
           label="plain search as the list grows")
    a.plot(d["check_dist"], d["check_recall"], "o", ms=2.5, color="#777777",
           label="checkpoints")
    style = {"fixed": (C.COLOR["fixed"], "D", "-"), "budget_beam": (C.COLOR["budget_beam"], "o", "-"),
             "one_shot": (C.COLOR["one_shot"], "s", "-"), "oracle": ("black", "*", "--")}
    for m, (dist, rec, stop) in d["stops"].items():
        color, mk, ls = style[m]
        a.axvline(dist, color=color, ls=ls, lw=0.8, alpha=0.7)
        a.plot([dist], [rec], marker=mk, color=color, ms=7, ls="none",
               label=f"{C.LABEL[m]} stops at L = {stop}")
    a.set_ylabel("recall@10 of this query")
    a.set_ylim(0, 1.05)
    a.set_xscale("log")
    a.legend(loc="lower right", fontsize="x-small")
    s = d["scores"][:-1]
    b.plot(d["check_dist"][:-1], np.maximum(s, 1e-9), "o-", color=C.COLOR["budget_beam"],
           ms=3, label="predicted gain per extra distance")
    b.axhline(d["price"], color="black", ls="--", lw=0.9, label="price")
    b.set_yscale("log")
    b.set_xlabel("distances computed (log)")
    b.set_ylabel("gain per distance (log)")
    b.legend(loc="upper right", fontsize="x-small")
    a.text(0.01, 0.98, "illustration, not a record", transform=a.transAxes, va="top",
           fontsize="x-small", color="#aa0000")
    return fig


def make():
    d = compute()
    plt = C.style()
    fig = draw(plt, d)
    files = C.save(fig, ID)
    plt.close(fig)
    return C.Output(ID, "figure", CAPTION.format(q=d["q"]),
                    "cached traces of msmarco1m (illustration, not a record)", C.Numbers(ID),
                    files, illustration=True)


if __name__ == "__main__":
    C.main(make)
