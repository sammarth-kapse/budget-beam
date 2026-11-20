"""Exports a dataset bundle as .fvecs / .ivecs for other codebases (tasks B0, B1, B2).

    ./.venv/bin/python scripts/export_fvecs.py gist1m
    ./.venv/bin/python scripts/export_fvecs.py msmarco1m --out /path/to/folder
    ./.venv/bin/python scripts/export_fvecs.py gist1m --halves     # what the `baselines` step reads

Writes <name>_base.fvecs, <name>_train.fvecs, <name>_test.fvecs and the exact
top-k neighbour ids <name>_gt_train.ivecs, <name>_gt_test.ivecs (k = the
bundle's k, row i of gt_* belongs to query i). Distances are squared L2.
With --halves it writes half A and half B of the test queries instead of the
whole test set (<name>_half_a.fvecs, <name>_gt_half_a.ivecs, ...): half A in
full, half B up to --max-queries (the reported queries of every timed step).
The default folder is $BUDGET_BEAM_DATA/<name>_fvecs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from budget_beam.calibrate import split_ab
from budget_beam.config import data_dir
from budget_beam.data import Bundle
from budget_beam.data.export import export_bundle
from budget_beam.experiments.setup import DEFAULT_TIMING


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="bundle name in $BUDGET_BEAM_DATA (e.g. gist1m)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--halves", action="store_true",
                        help="write half A and half B instead of the whole test set")
    parser.add_argument("--max-queries", type=int, default=DEFAULT_TIMING["max_queries"])
    args = parser.parse_args()

    bundle = Bundle.load(data_dir(), args.name)
    out = args.out or data_dir() / f"{args.name}_fvecs"
    if args.halves:
        half_a, half_b = split_ab(len(bundle.test))
        done = export_bundle(bundle, out, {"half_a": half_a,
                                           "half_b": half_b[: args.max_queries]})
        paths = list(done["paths"].values())
        if done["reused"]:
            print(f"{out} already holds this export")
    else:
        paths = bundle.export_vecs(out)
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
