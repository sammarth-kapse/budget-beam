"""Writes a corpus-size subset of a bundle (task E3, docs/DATA.md).

    PYTHONPATH=python ./.venv/bin/python scripts/subset_bundle.py msmarco1m 250000 --name msmarco250k
    PYTHONPATH=python ./.venv/bin/python scripts/subset_bundle.py msmarco1m 500000 --name msmarco500k

The base is the first N rows of one fixed permutation of SOURCE's base rows
(numpy default_rng(seed)), so with one seed the 250K subset lies inside the
500K one. Train and test queries are SOURCE's; exact ground truth is
recomputed on the subset. Refuses to overwrite an existing bundle.
"""
from __future__ import annotations

import argparse

from budget_beam.config import data_dir
from budget_beam.data import Bundle
from budget_beam.data.subset import subset_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="bundle name in $BUDGET_BEAM_DATA (e.g. msmarco1m)")
    parser.add_argument("n", type=int, help="base rows in the subset")
    parser.add_argument("--name", required=True, help="name of the new bundle")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    folder = data_dir()
    taken = [p for p in (folder / f"{args.name}.npz", folder / f"{args.name}.json") if p.exists()]
    if taken:
        raise SystemExit(f"refusing to overwrite {', '.join(map(str, taken))}")
    out = subset_bundle(Bundle.load(folder, args.source), args.n, args.name, args.seed)
    out.save(folder)
    print(f"wrote {folder / args.name}.npz: {len(out.base)} of {out.meta['subset_n_source']} "
          f"base rows of {args.source} (seed {args.seed}, rows {out.meta['subset_rows_digest']})")


if __name__ == "__main__":
    main()
