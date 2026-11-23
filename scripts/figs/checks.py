"""The numbers the report's text quotes, read from the records and compared with the
expected values given with task W1 (two decimals). Never forced: a mismatch is written to
report/CHECKS.md with both values."""
from __future__ import annotations

from . import common as C
from . import pairs as P
from .t5_tuned import all_cells


def _r(exp, *parts, field="time_speedup"):
    rec = C.load(exp, *parts)
    return C.ratio3(rec.at(field)) if rec.get("target_in_range", True) is not False else None


def _x(v):
    return "out of range" if v is None else f"{v:.2f}x"


def run() -> list[tuple[str, str, str, bool]]:
    out = []

    def check(name, expected, got):
        out.append((name, expected, got, expected == got))

    head = {"msmarco1m": (1.33, 1.53), "msmarco1m_nsg": (1.41, 1.57),
            "msmarco1m_vamana": (1.18, 1.49), "gist1m": (1.12, 1.17)}
    for exp, want in head.items():
        got = [_r(exp, "pareto", f"{C.tkey(t)}_budget_beam.json") for t in C.HEADLINE]
        check(f"headline {C.SHORT[exp]} 0.95 / 0.97",
              " / ".join(f"{w:.2f}x" for w in want), " / ".join(_x(g and g[0]) for g in got))
    dc, sc = all_cells()
    fmt = lambda c: (f"{c['win']} wins, {c['marginal win']} marginal, {c['tie']} ties, "
                     f"{c['loss']} losses, {c['unknown']} unknown over {c['cells']}")
    check("default-rule count", "14 wins, 2 marginal, 3 ties, 0 losses, 2 unknown over 21",
          fmt(dc))
    check("strongest-rival count", "3 wins, 1 marginal, 12 ties, 3 losses, 3 unknown over 22",
          fmt(sc))
    for exp, t, want in (("msmarco1m", 0.9, "0.98x loss"), ("msmarco1m", 0.92, "0.97x loss"),
                         ("msmarco1m_nsg", 0.9, "0.97x loss")):
        c = P.best(exp, t)
        check(f"T2b {C.SHORT[exp]} at {t:.2f} vs best one-shot", want,
              f"{_x(c.ratio and c.ratio[0])} {c.verdict}")
    for exp, want in (("msmarco1m", "1.06x"), ("gist1m", "1.03x")):
        got = [_r(exp, "overhead", f"{C.tkey(t)}_all_staged_total.json", field="per_dist_ratio")
               for t in C.HEADLINE]
        check(f"overhead per distance {C.SHORT[exp]} 0.95 / 0.97", f"{want} / {want}",
              " / ".join(_x(g[0]) for g in got))
    for exp, want in (("msmarco1m_k1", "1.74x / 1.95x"), ("msmarco1m_k100", "1.03x / 1.12x")):
        got = [_r(exp, "pareto", f"{C.tkey(t)}_budget_beam.json") for t in C.HEADLINE]
        check(f"{exp} 0.95 / 0.97", want, " / ".join(_x(g and g[0]) for g in got))
    import statistics
    for exp, want in (("msmarco1m", "1.59x"), ("gist1m", "1.16x")):
        rec = C.load(exp, "realload", "run.json")
        med = {m: statistics.median(c["per_s"] for c in rec["capacity"][m])
               for m in ("budget_beam", "fixed")}
        check(f"real-load capacity over fixed ef {C.SHORT[exp]}", want,
              _x(med["budget_beam"] / med["fixed"]))
    got = [_r("msmarco1m_vamana_ssd", "pareto", f"{C.tkey(t)}_budget_beam.json")
           for t in C.HEADLINE]
    check("SSD 0.95 / 0.97", "1.28x / 1.70x", " / ".join(_x(g and g[0]) for g in got))
    c = P.default("msmarco1m_vamana_ssd", 0.99)
    check("SSD best other rule at 0.99", "0.97x tie", f"{_x(c.ratio and c.ratio[0])} {c.verdict}")
    return out
