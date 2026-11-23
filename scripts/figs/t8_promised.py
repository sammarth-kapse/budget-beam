"""T8: what the mid-term promised and what was delivered, each with the records that show
it. Text only; the numbers are in the tables named."""
from __future__ import annotations

from . import common as C

ID = "T8"
ROWS = (
    ("Speedup at matched recall, 2 datasets, 2 graph types",
     "yes: MS MARCO 1M and GIST1M; HNSW, NSG, Vamana", "pareto/ (T3, F3)"),
    ("Beat a one-shot baseline", "yes against default rules (T3); level in time with a "
     "one-shot tuned per target (T5)", "pareto/vs_rule_*, tuned/caps_timed/"),
    ("Official DARTH / LAET code", "yes, HNSW only (their code)", "baselines/ (T4, F5)"),
    ("Flat latency under load, real server", "yes: recorded load runs and real-load records",
     "loaded/, realload/ (F7, T13)"),
    ("Load control", "yes", "loaded/, realload/ (F7)"),
    ("Tail within 1.5x of fixed ef's p99", "no in the default configuration; at some targets "
     "with a tuned cap of 256", "tuned/pareto/ (F6)"),
    ("Shadow labels as good as exact labels", "not tested", "-"),
    ("Gain grows with corpus size", "250K, 500K, 1M", "msmarco250k, msmarco500k (T10)"),
    ("Ablations", "yes (half A, counted)", "variants/, ablate/ (F9, T7, docs/ABLATIONS.md)"),
    ("Real SSD reads", "yes (K1, Vamana)", "msmarco1m_vamana_ssd/ (F11, T9b)"),
    ("One-shot under load", "yes (real-load records)", "realload/ (F7, T13)"),
)
CAPTION = "Promised at the mid-term and delivered, with the records that show it."


def make():
    for _, _, where in ROWS:
        for exp in ("msmarco1m_vamana_ssd", "msmarco250k", "msmarco500k"):
            if exp in where and not (C.RESULTS / exp).is_dir():
                raise C.RecordError(f"missing results/{exp}")
    files = C.write_table(ID, ["promised", "delivered", "records"], [list(r) for r in ROWS],
                          [CAPTION])
    return C.Output(ID, "table", CAPTION, "docs/PLAN.md phase 5; the records named",
                    C.Numbers(ID), files)


if __name__ == "__main__":
    C.main(make)
