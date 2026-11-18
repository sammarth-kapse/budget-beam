"""Task IMP-B: the cohesion row's values, from the graph's bottom-layer out-rows.

The C++ graph views `GraphIndex.adj` in place (an int32, C-contiguous (N, degree)
array, so the binding copies nothing) and an expansion reads a row up to its
first -1 (`Searcher::expand`). `OutRows` reads the same rows from Python, cut at
the first -1 as the kernel cuts them, and never writes to the graph; the HNSW
upper layers are not read. Self-loops (an NSG row may hold its own node) are
not edges between two members.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VALUES = ("members_linked", "edges_inside", "members_in_best_row", "new_from_previous",
          "log1p_indeg_best", "log1p_mean_indeg")
CHUNK = 256  # queries per block (memory: CHUNK * S * k * degree * k booleans)


@dataclass
class OutRows:
    rows: np.ndarray      # (N, degree) int32, -1 from each row's first -1 on
    degree: np.ndarray    # (N,) entries before the first -1
    indeg: np.ndarray     # (N,) how many out-rows hold the node (self-loops excluded)
    copied: bool          # whether the graph held an id after a -1 (then cut)

    @classmethod
    def of(cls, graph) -> "OutRows":
        return cls.from_adj(graph.adj)

    @classmethod
    def from_adj(cls, adj: np.ndarray) -> "OutRows":
        neg = adj < 0
        first = np.where(neg.any(1), neg.argmax(1), adj.shape[1])
        keep = np.arange(adj.shape[1])[None, :] < first[:, None]
        late = bool((adj[~keep] >= 0).any())
        rows = np.where(keep, adj, -1).astype(np.int32) if late else adj
        own = rows == np.arange(len(rows))[:, None]
        indeg = np.bincount(rows[(rows >= 0) & ~own], minlength=len(rows))
        return cls(rows, first.astype(np.int64), indeg, late)

    def facts(self) -> dict:
        return {"out_rows": "bottom layer, cut at the first -1 (as Searcher::expand)",
                "out_rows_cut_after_negative": self.copied,
                "graph_mean_out_degree": float(self.degree.mean()),
                "graph_mean_in_degree": float(self.indeg.mean())}

    def values(self, ids: np.ndarray) -> tuple[np.ndarray, float]:
        """(n, S, 6) cohesion values of the top-k `ids` (n, S, k), and the mean id
        comparisons per checkpoint of a linear scan: every entry of a member's out-row
        against the k members, and every entry of the previous members' rows against
        the new members (in-degrees are a per-node table, not compared)."""
        n, S, _ = ids.shape
        out = np.zeros((n, S, len(VALUES)), np.float64)
        comparisons = 0.0
        for lo in range(0, n, CHUNK):
            block, c = self._block(ids[lo:lo + CHUNK])
            out[lo:lo + CHUNK] = block
            comparisons += c
        return out, float(comparisons / (n * S))

    def _block(self, ids: np.ndarray) -> tuple[np.ndarray, float]:
        c, S, k = ids.shape
        valid = ids >= 0
        safe = np.where(valid, ids, 0)
        rows = self.rows[safe]                                      # (c, S, k, D)
        rows = np.where(valid[..., None], rows, -1)
        # edge[i, j]: member j is in member i's out-row
        edge = (rows[:, :, :, :, None] == ids[:, :, None, None, :]).any(3)
        edge &= valid[:, :, None, :] & ~np.eye(k, dtype=bool)
        out = np.zeros((c, S, len(VALUES)), np.float64)
        out[:, :, 0] = edge.any(2).sum(2)
        out[:, :, 1] = edge.sum((2, 3))
        out[:, :, 2] = edge[:, :, 0, :].sum(2)
        new = valid.copy()
        new[:, 1:] &= ~(ids[:, 1:, :, None] == ids[:, :-1, None, :]).any(-1)
        prev_rows = rows[:, :-1].reshape(c, S - 1, -1)              # (c, S-1, k * D)
        reached = (prev_rows[:, :, None, :] == ids[:, 1:, :, None]).any(-1)
        out[:, 1:, 3] = (reached & new[:, 1:]).sum(2)
        indeg = np.where(valid, self.indeg[safe], 0).astype(np.float64)
        out[:, :, 4] = np.log1p(indeg[:, :, 0])
        out[:, :, 5] = np.log1p(indeg.sum(2) / np.maximum(valid.sum(2), 1))
        deg = np.where(valid, self.degree[safe], 0)
        scans = deg.sum(2) * valid.sum(2)
        scans[:, 1:] += deg[:, :-1].sum(2) * new[:, 1:].sum(2)
        return out, float(scans.sum())
