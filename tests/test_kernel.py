"""Kernel speed work (K1) must not change what the kernel computes.

The NEON distance code, the vector prefetching, the 2-byte marks and the pile
of heaps all leave every distance, id, distance count, expansion and feature
bit-identical to the kernel that built the Nov 15 caches. The golden hashes
below were computed with that kernel (commit cda35bd) on arm64; the portable
build compiles its own sums, so they are checked on NEON builds only.
"""
import hashlib

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.config import DEFAULT_GRID

NEON = _core.L2_KERNEL == "neon"


def star_distances(dim: int, seed: int) -> np.ndarray:
    """Every distance from 8 queries to 128 vectors: a star graph whose entry
    links to all other nodes, searched with k = list size = 128."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((128, dim)).astype(np.float32)
    queries = rng.standard_normal((8, dim)).astype(np.float32)
    adj = -np.ones((128, 127), np.int32)
    adj[0] = np.arange(1, 128)
    graph = _core.Graph(base, adj, np.zeros(129, np.int64), np.zeros(1, np.int32), 0, 0, 0)
    out = _core.search(graph, queries, [128], None, 128, 1)
    assert np.all(out["work"][:, 0] == 128)
    order = np.argsort(out["ids"], axis=1)
    return np.take_along_axis(out["dists"], order, 1), base, queries


def two_layer_graph(n: int, dim: int, seed: int):
    """A random graph with an upper layer, built in NumPy only, so a trace on it
    depends on nothing but the kernel. Some rows end in padding."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, dim)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    adj = rng.integers(0, n, (n, 24)).astype(np.int32)
    adj[::2, 20:] = -1
    top = rng.choice(n, 60, replace=False)
    up_ptr = np.zeros(n + 1, np.int64)
    up_ptr[top + 1] = 8
    up_ptr = np.cumsum(up_ptr)
    up_nb = np.full(int(up_ptr[-1]), -1, np.int32)
    for node in top:
        up_nb[up_ptr[node]: up_ptr[node] + 8] = rng.choice(top, 8)
    graph = _core.Graph(base, adj, up_ptr, up_nb, 8, int(top[0]), 1)
    queries = rng.standard_normal((40, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return graph, queries


def digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


GOLDEN_DISTANCES = {32: "df5b39e17281a4ec", 64: "741865bdd760ed84", 384: "190c4ef26c39dab7",
                    960: "a9dd2ab921e8f488", 48: "1b4f4ce9fb48d846", 8: "c1107c42c33214c5",
                    1: "5de7f7e818d30bdd", 37: "e8ed2f1763c43021"}
GOLDEN_TRACES = {48: "94b14666980cb10e", 384: "f2116c762b69841a"}


@pytest.mark.parametrize("dim", list(range(1, 70)) + [96, 384, 960])
def test_distances_are_squared_l2(dim):
    dists, base, queries = star_distances(dim, dim)
    exact = ((queries[:, None, :].astype(np.float64) - base[None]) ** 2).sum(-1)
    assert np.allclose(dists, exact, rtol=2e-6, atol=1e-6)


@pytest.mark.skipif(not NEON, reason="golden values are for the NEON kernel")
@pytest.mark.parametrize("dim", list(GOLDEN_DISTANCES))
def test_distances_are_bit_identical_to_the_cache_kernel(dim):
    dists, _, _ = star_distances(dim, dim)
    sorted_dists = np.sort(dists, axis=1)  # the order the golden values were taken in
    assert digest(sorted_dists) == GOLDEN_DISTANCES[dim]


@pytest.mark.skipif(not NEON, reason="golden values are for the NEON kernel")
@pytest.mark.parametrize("dim", list(GOLDEN_TRACES))
def test_staged_traces_are_bit_identical_to_the_cache_kernel(dim):
    """Features (the pile count among them), ids, distances and work at every
    checkpoint of the full grid, through an upper-layer descent."""
    graph, queries = two_layer_graph(3000, dim, dim)
    tr = _core.trace(graph, queries, list(DEFAULT_GRID), 10, 1)
    assert digest(tr["feats"], tr["ids"], tr["dists"], tr["work"]) == GOLDEN_TRACES[dim]


def test_pile_takes_the_closest_and_counts_exactly():
    """Against a sorted list: ties in distance (integers) are broken by id."""
    rng = np.random.default_rng(3)
    pile, reference, next_id = _core.Pile(), [], 0
    for _ in range(60):
        for d in rng.integers(0, 40, rng.integers(0, 50)).astype(np.float32):
            pile.add(float(d), next_id)
            reference.append((float(d), next_id))
            next_id += 1
        limit = float(rng.integers(0, 45))
        assert pile.count_within(limit) == sum(d <= limit for d, _ in reference)
        n = int(rng.integers(0, 30))
        reference.sort()
        assert pile.take(n) == reference[:n]
        reference = reference[n:]
        assert len(pile) == len(reference)
        assert pile.count_within(limit) == sum(d <= limit for d, _ in reference)


def test_marks_survive_the_epoch_wrap():
    """The 2-byte marks are cleared after 32767 queries on one scratch; results
    must equal searches that never wrap."""
    graph, _ = two_layer_graph(2000, 8, 0)
    queries = np.random.default_rng(1).standard_normal((33000, 8)).astype(np.float32)
    one_scratch = _core.search(graph, queries, [32], None, 10, 1)
    for start in (0, 32700, 32760):
        chunk = queries[start: start + 300]
        fresh = _core.search(graph, chunk, [32], None, 10, 1)
        assert np.array_equal(fresh["ids"], one_scratch["ids"][start: start + 300])
        assert np.array_equal(fresh["work"], one_scratch["work"][start: start + 300])
