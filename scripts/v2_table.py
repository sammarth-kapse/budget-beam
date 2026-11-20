"""Prints the docs/V2.md table from the `variants` records (task V2a, half A).

    ./.venv/bin/python scripts/v2_table.py > /tmp/v2_table.md

Each cell is share of the oracle's saving / distance speedup over fixed ef /
model calls per query, at exactly the target on half A. A mark follows the
cell when the paired 95% interval of v1's distances over the row's excludes 1:
"+" fewer distances than v1, "-" more. Every row of every record is printed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from budget_beam.experiments.variants import ROWS

EXPERIMENTS = {"gist1m": "GIST1M HNSW", "msmarco1m": "MS MARCO HNSW",
               "msmarco1m_nsg": "MS MARCO NSG", "msmarco1m_vamana": "MS MARCO Vamana"}
TARGETS = (0.92, 0.95, 0.97, 0.98, 0.99)


def cell(r: dict) -> str:
    if not r["reachable"]:
        return "out of range"
    share, speed = r["oracle_share_dist"][0], r["dist_speedup_vs_fixed"][0]
    text = f"{share:.2f} / {speed:.2f}x / {r['model_calls_mean_at_target']:.1f}"
    v = r["vs_v1"]
    if r["variant"] != "v1" and v[1] is not None and (v[1] > 1 or v[2] < 1):
        text += " +" if v[1] > 1 else " -"
    if v[1] is None:
        text += " (no interval)"
    return text


def main(results: Path) -> None:
    head = "| Data | Row | " + " | ".join(str(t) for t in TARGETS) + " |"
    print(head)
    print("|" + " --- |" * (len(TARGETS) + 2))
    for exp, label in EXPERIMENTS.items():
        folder = results / exp / "variants"
        found = [p.name for p in sorted(folder.iterdir()) if p.is_dir() and p.name != "checks"]
        order = [r for r in ROWS if r in found] + [r for r in found if r not in ROWS]
        for name in order:
            cells = [cell(json.loads((folder / name / f"{t}.json").read_text())) for t in TARGETS]
            print(f"| {label} | {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
