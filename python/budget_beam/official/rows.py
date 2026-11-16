"""The rows of the `baselines` step: one of the authors' methods at one search budget.

B1 and B2 ran DARTH and LAET at the authors' efSearch 500, which stops them near
0.96 mean recall on GIST1M. Task B3 adds DARTH+ (`darth-plus`, the README's
default method) at the authors' settings, and all three methods at efSearch
1024, so the authors' code has a bar at 0.97 to 0.99. efSearch 1024 is not the
authors' setting; every record and table says so. Each row has its own records
(`<row>_<target>`), work folder and pipeline cache.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import authors

AUTHORS_EF = 500
NOT_AUTHORS = "not the authors' setting"
ORIGINAL = ("darth", "laet")  # B1, B2 (quiet run 4)


@dataclass(frozen=True)
class Row:
    name: str
    method: str  # the pipeline's method: darth | darth-plus | laet
    ef: int      # efSearch, the search budget of the method and of its training traces

    @property
    def authors_setting(self) -> bool:
        return self.ef == AUTHORS_EF

    @property
    def setting(self) -> str:
        if self.authors_setting:
            return "authors"
        return f"{NOT_AUTHORS} (efSearch {self.ef}; the authors use {AUTHORS_EF})"

    @property
    def driver_mode(self) -> str:
        return self.method.replace("-", "_")

    def settings(self) -> dict:
        """The method's settings with this row's efSearch, each with its source."""
        out = dict(authors.SETTINGS[self.method])
        if not self.authors_setting:
            out["efSearch"] = (self.ef, f"{NOT_AUTHORS}: task B3, the largest list size of "
                                        f"our grids; the authors' scripts use {AUTHORS_EF}")
        return out


ROWS = (Row("darth", "darth", AUTHORS_EF), Row("laet", "laet", AUTHORS_EF),
        Row("darth_plus", "darth-plus", AUTHORS_EF), Row("darth_ef1024", "darth", 1024),
        Row("darth_plus_ef1024", "darth-plus", 1024), Row("laet_ef1024", "laet", 1024))
BY_NAME = {row.name: row for row in ROWS}


def select(names=None) -> tuple[Row, ...]:
    """The named rows in the order of ROWS (all of them by default)."""
    if not names:
        return ROWS
    unknown = sorted(set(names) - set(BY_NAME))
    if unknown:
        raise ValueError(f"unknown baselines rows {unknown}; choose from {list(BY_NAME)}")
    return tuple(row for row in ROWS if row.name in set(names))
