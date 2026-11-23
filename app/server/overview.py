"""The Overview page's headline numbers, copied field by field from committed records
(`demo.recorded.source`), never computed: per experiment and headline target, Budget
Beam's pareto speedup over the fastest plain search, and its paired ratio over the best
other rule (`pareto/vs_rule_<t>_seconds`), each with its path and commits."""
from __future__ import annotations

from pathlib import Path

from demo.recorded import clean, source
from demo.wording import GRAPH_LABELS, HEADLINE_GRAPHS, SSD_NOTE

# Task K1-b: shown below the four, never inside the headline range (its own row).
SEPARATE = ("msmarco1m_vamana_ssd",)
SEPARATE_NOTE = ("A separate row, not part of the headline range: the Vamana graph above with "
                 "every expanded node read from the SSD, uncached (its own quiet-machine "
                 "pareto records, Nov 22). " + SSD_NOTE)

TARGETS = (0.95, 0.97)
NOTE = ("Copied from committed pareto records (all test queries, not used to train the "
        "model or choose its settings; quiet machine, five passes); the best other rule is the cheapest of our "
        "re-implemented rules at the target, paired; tuned rivals and the authors' code "
        "are on the Results page")


def _row(repo: Path, experiment: str, t: float) -> dict:
    base = Path("results") / experiment / "pareto"
    bb, bb_src = source(repo, base / f"{t}_budget_beam.json")
    rule, rule_src = source(repo, base / f"vs_rule_{t}_seconds.json")
    row = {"target": t, "sources": [bb_src, rule_src]}
    if bb is None:
        return {**row, "status": "no record"}
    row.update(status="recorded" if bb.get("target_in_range") else "out of range",
               time_speedup=clean(bb.get("time_speedup")), baseline=bb.get("baseline"),
               dist_speedup_vs_fixed=clean(bb.get("dist_speedup_vs_fixed")))
    if rule is not None:
        row["vs_rule"] = {"rival": rule.get("rival"), "ratio": clean(rule.get("ratio")),
                          "verdict": rule.get("verdict")}
    return row


def overview(repo: Path) -> dict:
    return {"note": NOTE, "targets": list(TARGETS),
            "experiments": [{"id": e, "label": GRAPH_LABELS[e],
                             "rows": [_row(repo, e, t) for t in TARGETS]}
                            for e in HEADLINE_GRAPHS],
            "separate": [{"id": e, "label": GRAPH_LABELS[e], "in_headline": False,
                          "note": SEPARATE_NOTE, "rows": [_row(repo, e, t) for t in TARGETS]}
                         for e in SEPARATE],
            "separate_note": "separate rows: shown below the four graphs, never inside the "
                             "headline range"}
