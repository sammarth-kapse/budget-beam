"""Prints the `ablate` tables from the records on disk (task E8, docs/ABLATIONS.md).

    PYTHONPATH=python python scripts/ablate_table.py msmarco1m
    PYTHONPATH=python python scripts/ablate_table.py gist1m --results results

Reads every record under results/<exp>/ablate/ (rows in step order, then the
depth records one row per target, group and rule, then any other folder), fits
and times nothing. Every record is printed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from budget_beam.cli import format_table
from budget_beam.experiments.ablate_filter import records_on_disk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(format_table("ablate", records_on_disk(args.results / args.experiment / "ablate")))


if __name__ == "__main__":
    main()
