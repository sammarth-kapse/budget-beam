"""Exports a dataset bundle as .fvecs / .ivecs for other codebases (task B0).

    python scripts/export_fvecs.py gist1m
    python scripts/export_fvecs.py msmarco1m --out /path/to/folder

Writes <name>_base.fvecs, <name>_train.fvecs, <name>_test.fvecs and the exact
top-k neighbour ids <name>_gt_train.ivecs, <name>_gt_test.ivecs (k = the
bundle's k, row i of gt_* belongs to query i). Distances are squared L2.
The default folder is $BUDGET_BEAM_DATA/<name>_fvecs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from budget_beam.config import data_dir
from budget_beam.data import Bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="bundle name in $BUDGET_BEAM_DATA (e.g. gist1m)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    bundle = Bundle.load(data_dir(), args.name)
    out = args.out or data_dir() / f"{args.name}_fvecs"
    for path in bundle.export_vecs(out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
