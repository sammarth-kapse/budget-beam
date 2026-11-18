"""The `Ablation` row spec of the `ablate` step (tasks E8, IMP-A, R1, IMP-B)."""
from __future__ import annotations

from dataclasses import dataclass

CAP = 256  # one_shot_cap256's max_list


@dataclass(frozen=True)
class Ablation:
    name: str
    family: str
    changed: str
    kind: str = "budget_beam"       # budget_beam | one_shot | floor | bound | price
    horizons: tuple | None = None   # None: the default
    grid: str = "default"           # a key of grids(), or the default grid
    features: str | None = None     # a name in FEATURES
    train_n: int | None = None      # fit on the first n of a fixed permutation
    trees_leaves: tuple | None = None
    seed: int = 0                   # gain: table subsample and forest; need: forest
    max_list: int | None = None     # one_shot only
    floor: float | None = None
    bound: str | None = None        # bound rows: "exact" or "done"
    price_a: float | None = None    # price rows: a in exp(a * (n - m))
    label: str | None = None        # rival rows: a key of ablate_rival.LABELS
    quantile: float | None = None   # rival rows: the need model's quantile loss
    boot: int | None = None         # rival rows: bootstrap resample seed
    signal: str | None = None       # signal rows: a key of ablate_signal.SIGNALS (or ZERO)
    final_weight: float | None = None  # final rows: weight of the label-0 rows

    @property
    def cached_model(self) -> bool:
        """Whether this row is v1's or one_shot's own cached model, unchanged."""
        return (self.horizons is None and self.grid == "default" and self.features is None
                and self.train_n is None and self.trees_leaves is None and self.seed == 0
                and self.label is None and self.quantile is None and self.boot is None
                and self.signal is None and self.kind != "final")
