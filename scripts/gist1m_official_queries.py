"""GIST1M's official 1,000 queries as the holdout file gist1m_official (task O, DECISIONS 67).

    PYTHONPATH=python ./.venv/bin/python scripts/gist1m_official_queries.py

Reads gist_query.fvecs and gist_groundtruth.ivecs from the folder the bundle was
imported from (default $BUDGET_BEAM_DATA/raw/gist), checks the bundle's base is
gist_base.fvecs row for row, drops (and counts) every official query equal by
content to a bundle train or test query, computes exact top-10 ids and k-th
distances against the base, checks them against the official ground truth, and
writes $BUDGET_BEAM_DATA/<name>.npz and .json with data/holdout.make_holdout (the
nearest-training-query cosines and near-train shares included). Refuses to
overwrite an existing file. Counted work only; nothing is searched or timed.
"""
from __future__ import annotations

import argparse
import sys

from budget_beam.config import data_dir
from budget_beam.data import Bundle
from budget_beam.data.gist_official import official_holdout
from budget_beam.records import code_state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default=None, help="folder with the gist_*.fvecs files "
                        "(default: $BUDGET_BEAM_DATA/raw/gist)")
    parser.add_argument("--bundle", default="gist1m")
    parser.add_argument("--name", default="gist1m_official")
    args = parser.parse_args()

    folder = data_dir()
    for ext in ("npz", "json"):
        if (folder / f"{args.name}.{ext}").exists():
            raise SystemExit(f"{folder / args.name}.{ext} exists; it is written once (move "
                             "it away to rebuild)")
    raw = args.raw or folder / "raw" / "gist"
    bundle = Bundle.load(folder, args.bundle)
    state = code_state()
    meta = {"raw_folder": str(raw), "script": "scripts/gist1m_official_queries.py",
            "git_sha": state["git_sha"], "git_dirty": state["git_dirty"]}
    try:
        h = official_holdout(raw, bundle, args.name, meta)
    except (ValueError, FileNotFoundError) as err:
        raise SystemExit(f"refused: {err}") from err
    h.save(folder)
    m = h.meta
    d, gt, near = m["dropped"], m["official_gt_check"], m["near_train"]["share"]
    print(f"saved {args.name}: {d['kept']} of {d['n_official']} official queries -> {folder}")
    print(f"dropped: {d['equal_to_train']} equal to a train query, {d['equal_to_test']} to a "
          f"test query (official rows {d['official_rows_dropped']})")
    print(f"repeats within the kept queries: {m['repeats_within_kept']['distinct']} distinct "
          f"of {d['kept']}; kept queries equal to a learn vector: "
          f"{m['kept_equal_to_a_learn_vector']}")
    print(f"official ground truth: top-{gt['k']} ids match on {gt['ids_match_share']:.2%} "
          f"({gt['ids_match_queries']} of {gt['queries']}); tie-aware recall of the official "
          f"ids {gt['tie_aware_recall_of_official_ids']:.4f}")
    print(f"nearest training query at cosine >= {m['near_train']['threshold']}: half A "
          f"{near['half_a']:.2%}, half B {near['half_b']:.2%}, official {near['holdout']:.2%}")


if __name__ == "__main__":
    sys.exit(main())
