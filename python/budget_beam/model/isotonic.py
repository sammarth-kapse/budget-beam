"""Variant E2: a monotone map per checkpoint on the gain model's output.

The diagnosis (docs/DIAGNOSIS.md, T3) found the gain model calibrated on
average but 1.7 to 3.1 times too high among its low predictions, where more
than 99% of true gains are 0. At the low prices of high targets those rows
keep finished queries searching. An isotonic fit of the true gain on the
prediction, one per checkpoint, removes that bias without changing the
ranking within a checkpoint.

The map is fitted on training queries the forest never saw (a held-out part
of the training traces), never on test queries. A map fitted on the forest's
own rows would learn its in-sample error, which is smaller than its error on
new queries. The map is stored in the forest (`FlatForest.map_*`) and
applied by the C++ evaluator after the trees' sum, so every decision still
goes through one C++ path. It cannot be folded into the leaves themselves: a
nonlinear map of a sum of trees is not a sum of trees.
"""
from __future__ import annotations

import numpy as np

from .gbdt import FlatForest

STAGE_INPUT = 0  # the checkpoint index is input 0 of every model (`bb::kStage`)


def holdout_split(n: int, share: float, seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    """(fit, held-out) training query indices, disjoint, together all of them."""
    perm = np.random.default_rng(seed).permutation(n)
    n_out = int(round(n * share))
    return np.sort(perm[n_out:]), np.sort(perm[:n_out])


def fit_stage_maps(forest: FlatForest, x: np.ndarray, y: np.ndarray, stage: np.ndarray,
                   n_maps: int) -> FlatForest:
    """The forest with one increasing piecewise-linear map per checkpoint.

    `x` are model inputs of held-out rows, `y` their true gains and `stage`
    their checkpoint. Each map is sklearn's isotonic fit of y on the raw
    prediction, interpolated linearly between its knots and constant outside
    them (what `bb::Forest::mapped` evaluates). A checkpoint with no rows
    gets the identity on [0, 1].
    """
    from sklearn.isotonic import IsotonicRegression

    raw = forest.predict_raw(x)
    starts, xs, ys = [0], [], []
    for s in range(n_maps):
        pick = stage == s
        if pick.any():
            iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
            iso.fit(raw[pick], y[pick])
            kx, ky = np.asarray(iso.X_thresholds_, np.float64), np.asarray(iso.y_thresholds_,
                                                                            np.float64)
        else:
            kx, ky = np.array([0.0, 1.0]), np.array([0.0, 1.0])
        xs.append(kx)
        ys.append(ky)
        starts.append(starts[-1] + len(kx))
    return FlatForest(forest.feature, forest.threshold, forest.left, forest.right,
                      forest.value, forest.nan_left, forest.roots, forest.base,
                      map_input=STAGE_INPUT, map_start=np.asarray(starts, np.int32),
                      map_x=np.concatenate(xs), map_y=np.concatenate(ys))
