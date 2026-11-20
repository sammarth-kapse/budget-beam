"""Prints the `ablate` tables from the records on disk (task E8, docs/ABLATIONS.md).

    PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py msmarco1m
    PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py gist1m --results results
    PYTHONPATH=python ./.venv/bin/python scripts/ablate_table.py --verdicts

Reads every record under results/<exp>/ablate/ (rows in step order, then the
depth records one row per target, group and rule, then any other folder), fits
and times nothing. Every record is printed. --verdicts reads the signal and
final rows of the four experiments (task IMP-B) and prints PASS-A, EFFECT or
DROP per row (`experiments/ablate_verdicts.py`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from budget_beam.cli import format_table
from budget_beam.experiments import ablate_verdicts as AV
from budget_beam.experiments.ablate_filter import records_on_disk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--verdicts", action="store_true",
                        help="the IMP-B verdicts over the experiments below")
    parser.add_argument("--experiments", nargs="+", default=list(AV.EXPERIMENTS))
    args = parser.parse_args()
    if args.verdicts:
        print(AV.tables(args.results, args.experiments))
        return
    if args.experiment is None:
        parser.error("give an experiment, or --verdicts")
    print(format_table("ablate", records_on_disk(args.results / args.experiment / "ablate")))


if __name__ == "__main__":
    main()
