"""Prints the `ablate` tables from the records on disk (task E8, docs/ABLATIONS.md).

    PYTHONPATH=python python scripts/ablate_table.py msmarco1m
    PYTHONPATH=python python scripts/ablate_table.py gist1m --results results

Reads every record under results/<exp>/ablate/ (rows in step order, then any
other folder), fits and times nothing. Every record is printed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from budget_beam.cli import format_table
from budget_beam.experiments.ablate_rows import ablations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    folder = args.results / args.experiment / "ablate"
    found = [p.name for p in sorted(folder.iterdir()) if p.is_dir()]
    known = [a.name for a in ablations()]
    order = [n for n in known if n in found] + [n for n in found if n not in known]
    records = []
    for name in order:
        files = sorted((folder / name).glob("*.json"), key=lambda p: p.stem)
        records += [json.loads(p.read_text()) for p in files]
    rows = [r for r in records if r.get("kind") == "ablation"]
    rows.sort(key=lambda r: (order.index(r["row"]), r["target"]))
    print(format_table("ablate", rows + [r for r in records if r.get("kind") != "ablation"]))


if __name__ == "__main__":
    main()
