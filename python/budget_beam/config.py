"""Project-wide defaults. Experiments override these through their YAML config."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# List sizes at which a search pauses for a checkpoint (about 25% growth).
DEFAULT_GRID = (16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192,
                256, 320, 384, 512, 640, 768, 1024)
# How many checkpoints ahead the gain model looks.
DEFAULT_HORIZONS = (1, 2, 4, 8)


@dataclass(frozen=True)
class SearchConfig:
    k: int = 10
    grid: tuple[int, ...] = DEFAULT_GRID
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    fixed_step: float = 1.06  # the fixed-ef baseline may pick any size on this fine grid

    @property
    def n_stages(self) -> int:
        return len(self.grid)

    @property
    def fixed_efs(self) -> tuple[int, ...]:
        """Candidate list sizes for fixed ef: about 6% apart, from k to the grid's end."""
        sizes, ef = [], float(self.k)
        while ef < self.grid[-1]:
            sizes.append(int(round(ef)))
            ef *= self.fixed_step
        return tuple(sorted(set(sizes + [self.grid[-1]])))


def data_dir() -> Path:
    """Where datasets, graphs and traces live (never inside git)."""
    return Path(os.environ.get("BUDGET_BEAM_DATA", "data"))
