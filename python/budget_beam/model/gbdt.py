"""Gradient-boosted trees: train in Python, flatten, predict in C++.

Two interchangeable backends: LightGBM when installed, otherwise
scikit-learn's HistGradientBoostingRegressor. Either way the trained model is
flattened into plain arrays (`FlatForest`), and every prediction the project
uses, offline or online, goes through the same C++ evaluator.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from .. import _core

# Small on purpose: a prediction must cost well under a microsecond, because a
# whole query takes only tens of microseconds on a fast kernel. Bigger forests
# were no more useful for the stop decision in our model-size ablation.
DEFAULT_PARAMS = dict(n_estimators=30, learning_rate=0.15, num_leaves=15,
                      min_child_samples=50, seed=0)


@dataclass
class FlatForest:
    feature: np.ndarray    # int32, -1 at leaves
    threshold: np.ndarray  # float64, go left when x <= threshold
    left: np.ndarray       # int32
    right: np.ndarray      # int32
    value: np.ndarray      # float64 leaf outputs
    nan_left: np.ndarray   # uint8
    roots: np.ndarray      # int32, one per tree
    base: float = 0.0
    # Optional monotone output map per value of input `map_input` (variant E2,
    # `model/isotonic.py`); -1 = none, as in every default model.
    map_input: int = -1
    map_start: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    map_x: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    map_y: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    _core_forest: object = None

    @property
    def core(self):
        if self._core_forest is None:
            self._core_forest = _core.Forest(self.feature, self.threshold, self.left,
                                             self.right, self.value, self.nan_left,
                                             self.roots, float(self.base),
                                             int(self.map_input), self.map_start,
                                             self.map_x, self.map_y)
        return self._core_forest

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.core.predict(np.ascontiguousarray(x, np.float32))

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        """The trees' sum before the output map (what the map is fitted on)."""
        return self.core.predict_raw(np.ascontiguousarray(x, np.float32))

    @property
    def n_nodes(self) -> int:
        return int(len(self.feature))

    def to_arrays(self, prefix: str) -> dict:
        return {f"{prefix}{f.name}": np.asarray(getattr(self, f.name))
                for f in fields(self) if not f.name.startswith("_")}

    @classmethod
    def from_arrays(cls, arrays, prefix: str) -> "FlatForest":
        names = [f.name for f in fields(cls) if not f.name.startswith("_")]
        # Models saved before the output map existed have no map fields.
        values = {n: arrays[f"{prefix}{n}"] for n in names if f"{prefix}{n}" in arrays}
        values["base"] = float(values["base"])
        if "map_input" in values:
            values["map_input"] = int(values["map_input"])
        return cls(**values)


def fit_forest(x: np.ndarray, y: np.ndarray, backend: str = "auto",
               sample_weight: np.ndarray | None = None, **overrides) -> FlatForest:
    """Fits a regressor on (x, y) and returns it flattened.

    Squared error unless `loss="quantile"` with `quantile` in (0, 1) is given
    (task R1's q rows); `sample_weight` weights rows (task IMP-B's p_final
    rows). No default model passes any of them.
    """
    params = {**DEFAULT_PARAMS, **overrides}
    loss = params.setdefault("loss", "squared_error")
    if loss not in ("squared_error", "quantile"):
        raise ValueError(f"unknown loss {loss!r}")
    if loss == "quantile" and not 0 < params.get("quantile", -1) < 1:
        raise ValueError("a quantile loss needs a quantile in (0, 1)")
    if backend == "auto":
        backend = "lightgbm" if _has_lightgbm() else "sklearn"
    if sample_weight is not None and len(sample_weight) != len(y):
        raise ValueError("sample_weight needs one weight per row")
    if backend == "lightgbm":
        return _fit_lightgbm(x, y, params, sample_weight)
    if backend == "sklearn":
        return _fit_sklearn(x, y, params, sample_weight)
    raise ValueError(f"unknown backend {backend!r}")


def _has_lightgbm() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except ImportError:
        return False


class _Builder:
    """Accumulates tree nodes from any backend into flat arrays."""

    def __init__(self):
        self.cols = {name: [] for name in
                     ("feature", "threshold", "left", "right", "value", "nan_left")}
        self.roots = []

    def add(self, feature=-1, threshold=0.0, value=0.0, nan_left=1) -> int:
        row = dict(feature=feature, threshold=threshold, left=-1, right=-1,
                   value=value, nan_left=nan_left)
        for name, v in row.items():
            self.cols[name].append(v)
        return len(self.cols["feature"]) - 1

    def link(self, node: int, left: int, right: int) -> None:
        self.cols["left"][node] = left
        self.cols["right"][node] = right

    def finish(self, base: float) -> FlatForest:
        c = self.cols
        return FlatForest(np.array(c["feature"], np.int32),
                          np.array(c["threshold"], np.float64),
                          np.array(c["left"], np.int32), np.array(c["right"], np.int32),
                          np.array(c["value"], np.float64),
                          np.array(c["nan_left"], np.uint8),
                          np.array(self.roots, np.int32), base)


def _fit_lightgbm(x, y, p, weight=None) -> FlatForest:
    import lightgbm as lgb
    model = lgb.LGBMRegressor(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
        num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
        subsample=0.7, subsample_freq=1, random_state=p["seed"], verbose=-1,
        **({"objective": "quantile", "alpha": p["quantile"]} if p["loss"] == "quantile"
           else {}))
    model.fit(x, y, sample_weight=weight)
    b = _Builder()

    def walk(node) -> int:
        if "leaf_value" in node:
            return b.add(value=node["leaf_value"])
        me = b.add(feature=node["split_feature"], threshold=node["threshold"],
                   nan_left=int(node.get("default_left", True)))
        b.link(me, walk(node["left_child"]), walk(node["right_child"]))
        return me

    for tree in model.booster_.dump_model()["tree_info"]:
        b.roots.append(walk(tree["tree_structure"]))
    return b.finish(base=0.0)  # LightGBM folds the average into the first tree


def _fit_sklearn(x, y, p, weight=None) -> FlatForest:
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(
        max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
        max_leaf_nodes=p["num_leaves"], min_samples_leaf=p["min_child_samples"],
        early_stopping=False, random_state=p["seed"],
        **({"loss": "quantile", "quantile": p["quantile"]} if p["loss"] == "quantile"
           else {}))
    model.fit(x, y, sample_weight=weight)
    b = _Builder()
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        offset = len(b.cols["feature"])
        b.roots.append(offset)
        for n in nodes:
            if n["is_leaf"]:
                b.add(value=float(n["value"]))
            else:
                me = b.add(feature=int(n["feature_idx"]),
                           threshold=float(n["num_threshold"]),
                           nan_left=int(n["missing_go_to_left"]))
                b.link(me, offset + int(n["left"]), offset + int(n["right"]))
    return b.finish(base=float(np.ravel(model._baseline_prediction)[0]))
