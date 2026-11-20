"""Imports GIST1M (TEXMEX, 960-d) as a dataset bundle (task D1).

    ./.venv/bin/python -m budget_beam.data.gist /path/to/gist --name gist1m

The folder holds the files of ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz:
gist_base.fvecs (1M), gist_learn.fvecs (500K), gist_query.fvecs (1K) and
gist_groundtruth.ivecs. The official query set is too small to train a model
and calibrate on, so train and test queries are disjoint samples of the learn
set. The learn set holds repeated vectors, so a sample of distinct rows can
still put one vector in two query sets (the bundle check found 2 train vectors
in half A and 5 in half B); every learn vector that occurs more than once is
dropped, all its copies, before sampling. The official queries are used only
to check that the files were read correctly. Vectors are not normalized:
distances are squared L2 on raw GIST.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ..config import data_dir
from ..metrics import tie_aware_recall
from .bundle import Bundle
from .ground_truth import exact_topk
from .vecs import count_vecs, read_vecs

FILES = {"base": "gist_base.fvecs", "learn": "gist_learn.fvecs",
         "query": "gist_query.fvecs", "groundtruth": "gist_groundtruth.ivecs"}
MIN_OFFICIAL_RECALL = 0.99
CHUNK_ROWS = 65536  # learn rows hashed at a time: the 500K x 960 file is never all in memory


def repeated_rows(path: str | Path, chunk_rows: int = CHUNK_ROWS) -> np.ndarray:
    """Rows of a .fvecs file whose vector occurs more than once in it (every
    copy), sorted. Rows are grouped by a digest of their bytes, and a group's
    rows are then compared by value, as the bundle's content check does."""
    n = count_vecs(path)
    groups: dict[bytes, list[int]] = {}
    for start in range(0, n, chunk_rows):
        block = read_vecs(path, np.arange(start, min(n, start + chunk_rows)))
        for i, row in enumerate(block):
            digest = hashlib.blake2b(row.tobytes(), digest_size=16).digest()
            groups.setdefault(digest, []).append(start + i)
    repeated = []
    for rows in (rows for rows in groups.values() if len(rows) > 1):
        vectors = read_vecs(path, np.array(rows))
        repeated += [r for i, r in enumerate(rows)
                     if any(np.array_equal(vectors[i], vectors[j])
                            for j in range(len(rows)) if j != i)]
    return np.array(sorted(repeated), np.int64)


def sample_query_rows(n_learn: int, n_train: int, n_test: int, seed: int = 0,
                      exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint train and test rows of the learn set, drawn without replacement
    from the rows not in `exclude`. With nothing excluded the draw is the one
    earlier bundles used."""
    eligible = np.setdiff1d(np.arange(n_learn), [] if exclude is None else exclude)
    if n_train + n_test > len(eligible):
        raise ValueError(f"asked for {n_train + n_test} queries from {len(eligible)} "
                         "distinct learn vectors")
    rows = eligible[np.random.default_rng(seed).choice(len(eligible), n_train + n_test,
                                                       replace=False)]
    return rows[:n_train], rows[n_train:]


def official_recall(base: np.ndarray, folder: Path, k: int,
                    n_check: int) -> tuple[float, int]:
    """Tie-aware recall of the official ground truth against our exact search, and
    the number of official queries it was measured on.

    Run on the first official queries before the expensive part, so a file
    read wrongly fails in seconds instead of after the full ground truth.
    """
    queries = read_vecs(folder / FILES["query"])[:n_check]
    official = read_vecs(folder / FILES["groundtruth"])[:n_check, :k]
    _, kth = exact_topk(base, queries, k)
    dists = ((base[official] - queries[:, None, :]) ** 2).sum(-1)
    return float(tie_aware_recall(dists, kth).mean()), len(queries)


def import_gist(folder: str | Path, name: str = "gist1m", n_train: int = 20_000,
                n_test: int = 5_000, seed: int = 0, k: int = 10,
                n_check: int = 100) -> Bundle:
    """Reads base vectors, samples queries from the learn set, computes ground truth."""
    folder = Path(folder)
    missing = [f for f in FILES.values() if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"{folder} lacks {missing}; see docs/DATA.md")

    base = read_vecs(folder / FILES["base"])
    check, n_checked = official_recall(base, folder, k, n_check)
    if check < MIN_OFFICIAL_RECALL:
        raise ValueError(f"official ground truth disagrees with exact search on {folder} "
                         f"(recall {check:.4f}); the files were not read correctly")

    n_learn = count_vecs(folder / FILES["learn"])
    repeated = repeated_rows(folder / FILES["learn"])
    train_rows, test_rows = sample_query_rows(n_learn, n_train, n_test, seed, repeated)
    train = read_vecs(folder / FILES["learn"], train_rows)
    test = read_vecs(folder / FILES["learn"], test_rows)
    if train.shape[1] != base.shape[1]:
        raise ValueError(f"learn vectors are {train.shape[1]}-d, base {base.shape[1]}-d")

    meta = {"source": "TEXMEX GIST1M (gist.tar.gz)", "normalized": False,
            "queries": "disjoint samples of gist_learn.fvecs (first n_train rows of the "
                       "draw are train, the rest test), drawn from the learn vectors "
                       "that occur once",
            "n_learn": n_learn, "learn_repeated_rows_dropped": int(len(repeated)),
            "sample_seed": seed,
            "official_gt_check": {"queries": n_checked, "recall": check}}
    return Bundle.from_vectors(name, base, train, test, k=k, meta=meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder with the extracted gist_*.fvecs files")
    parser.add_argument("--name", default="gist1m")
    parser.add_argument("--train", type=int, default=20_000)
    parser.add_argument("--test", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    bundle = import_gist(args.folder, args.name, args.train, args.test, args.seed)
    bundle.save(data_dir())
    print(f"saved {args.name}: base {bundle.base.shape}, train {bundle.train.shape}, "
          f"test {bundle.test.shape} (dropped "
          f"{bundle.meta['learn_repeated_rows_dropped']} repeated learn rows), official "
          f"ground truth recall {bundle.meta['official_gt_check']['recall']:.4f} "
          f"-> {data_dir()}")
