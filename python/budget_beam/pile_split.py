"""Task IMP-O2: split the resume part of IMP-O into the pile's adds and seals.

    python -m budget_beam.pile_split configs/msmarco1m.yaml [--reps 21]

The `overhead` step prices resume (v1's checkpoints, no features or policy)
against plain search on the same work, and plain_pile shows that all of it is
the pile; it cannot split adds from seals without a clock inside the search.
Here the pile's operations are logged from real searches (untimed: each query
of half B through v1's checkpoints up to its stop at v1's committed `timed`
knob, the overhead step's resume schedules) and replayed alone on a fresh pile,
with one clock around each whole replay:
  adds        every add, no take;
  adds_seals  adds, and an empty take where each widen is (a seal, nothing popped);
  full        adds and the logged takes;
  full_counts full, plus frontier_close's count at every checkpoint (v1's path).
Modes rotate every repetition; each mode keeps its median over repetitions.
seal = adds_seals - adds. A replay runs with the pile in cache and none of the
search around it, so it prices the pile's own instructions, not what they cost
inside a search; it is a counted microbenchmark, labelled provisional.

Also counted from the logs: entries added and sealed per query, and the seals
a pile that seals a batch only when a widen reaches it (IMP-O candidate 1)
would skip. Both piles are replayed from the same logs, in the same rotated
repetitions, and must take the same entries and count the same: `eager`, the
pre-IMP-O2 pile (bb/pile_eager.h), and `current`, bb::Pile (the same code
before IMP-O2's kernel change, the reach-only pile after it; its adds_seals
then seals nothing, since an empty take reaches no batch). current - eager in
`full_counts` is the change's saving on the pile's own work.
Records: results/<exp>/<folder>/<target>.json (--folder, default pile_split).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import _core
from .experiments.overhead import committed_knob
from .experiments.setup import load_config, open_workspace
from .records import code_state

MODES = ("adds", "adds_seals", "full", "full_counts")
PILES = ("eager", "current")
LABEL = "provisional, counted microbenchmark (pile replayed alone, no search around it)"


def stage_slices(ends: np.ndarray) -> list[slice]:
    starts = np.concatenate([[0], ends[:-1]])
    return [slice(int(a), int(b)) for a, b in zip(starts, ends)]


def seal_counts(log) -> dict:
    """Per query: entries added; entries the eager pile seals (every batch a
    widen follows); entries a reach-only pile seals (a batch is made a heap
    when a widen takes from it, which it does iff it takes the batch's closest
    entry, since takes are the closest entries overall)."""
    q_end = log.query_end
    adds, taken = stage_slices(log.add_end), stage_slices(log.taken_end)
    keys, took = log.keys, log.taken
    out = {"added": [], "eager_sealed": [], "lazy_sealed": [], "eager_seals": [],
           "lazy_seals": [], "batches_never_reached": [], "entries_never_reached": []}
    for q, (a, b) in enumerate(zip(np.concatenate([[0], q_end[:-1]]), q_end)):
        stages = range(int(a), int(b))
        sizes = [adds[s].stop - adds[s].start for s in stages]
        open_batches = []  # (stage, keys) not yet sealed by the reach-only pile
        lazy_sealed = lazy_seals = 0
        for i, s in enumerate(stages):
            if i > 0:
                got = took[taken[s]]
                still = []
                for st, ks in open_batches:
                    if len(got) and np.isin(ks.min(), got):
                        lazy_sealed += len(ks)
                        lazy_seals += 1
                    else:
                        still.append((st, ks))
                open_batches = still
            if sizes[i]:
                open_batches.append((s, keys[adds[s]]))
        # eager: take() at the start of stage i > 0 seals batch i - 1
        eager = [sz for sz in sizes[:-1] if sz]
        out["added"].append(sum(sizes))
        out["eager_sealed"].append(sum(eager))
        out["eager_seals"].append(len(eager))
        out["lazy_sealed"].append(lazy_sealed)
        out["lazy_seals"].append(lazy_seals)
        last = int(b) - 1
        never = [ks for st, ks in open_batches if st != last]
        out["batches_never_reached"].append(len(never))
        out["entries_never_reached"].append(sum(len(ks) for ks in never))
    return {k: float(np.mean(v)) for k, v in out.items()}


def time_modes(log, n_queries: int, reps: int, modes=MODES, piles=PILES) -> dict:
    """{pile: {mode: us per query}}: median over `reps` rotated repetitions."""
    runs = [(p, m) for p in piles for m in modes]
    secs = {r: [] for r in runs}
    for r in runs:  # warm-up
        _core.pile_replay(log, r[1], r[0])
    for rep in range(reps):
        shift = rep % len(runs)
        for r in runs[shift:] + runs[:shift]:
            secs[r].append(_core.pile_replay(log, r[1], r[0])[0])
    out = {p: {} for p in piles}
    for (p, m), s in secs.items():
        us = np.asarray(s) * 1e6 / n_queries
        out[p][m] = {"median": float(np.median(us)), "min": float(us.min()),
                     "max": float(us.max())}
    return out


def check_piles(log) -> dict:
    """Both piles take what the search took and count the same."""
    same, counts = {}, {}
    for p in PILES:
        same[p], counts[p] = _core.pile_replay_check(log, p)
    return {"takes_equal_log": {p: bool(v) for p, v in same.items()},
            "counts_equal": bool(np.array_equal(counts["eager"], counts["current"]))}


def committed_us(ws, target: float, arm: str) -> float | None:
    path = ws.config.results_dir / "overhead" / f"{target}_{arm}.json"
    return json.loads(path.read_text())["us_per_query"][0] if path.exists() else None


def committed_part(ws, target: float, part: str) -> float | None:
    path = ws.config.results_dir / "overhead" / f"{target}_all_{part}.json"
    return json.loads(path.read_text())["us_per_query"][0] if path.exists() else None


def split(ws, target: float, reps: int) -> dict:
    cfg = ws.config
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries = ws.bundle.test[picked]
    traces_b = ws.test.subset(picked)
    knob = committed_knob(ws, target, "budget_beam")
    stops = ws.specs()["budget_beam"].stops(traces_b, knob["knob"])
    grid = [int(g) for g in cfg.grid]
    upto = [grid[: s + 1] for s in stops]
    logs = {"resume": _core.pile_log(ws.graph.core, queries, upto, cfg.k, False),
            "v1_path": _core.pile_log(ws.graph.core, queries, upto, cfg.k, True),
            "plain_pile": _core.pile_log(ws.graph.core, queries,
                                         [[grid[s], grid[s]] for s in stops], cfg.k, False)}
    n = len(picked)
    out = {"target": target, "knob": knob, "n_queries": n, "reps": reps,
           "timing_label": LABEL, "queries": f"half B, first {n}"}
    for name, log in logs.items():
        out[name] = {"counts": seal_counts(log), "checks": check_piles(log),
                     "us_per_query": time_modes(log, n, reps)}
    v1_us = committed_us(ws, target, "v1")
    eager = out["resume"]["us_per_query"]["eager"]
    seal = eager["adds_seals"]["median"] - eager["adds"]["median"]
    out["seal_us_per_query"] = seal
    out["committed_v1_us_per_query"] = v1_us
    out["committed_resume_part_us"] = committed_part(ws, target, "resume")
    out["committed_pile_adds_part_us"] = committed_part(ws, target, "pile_adds")
    out["seal_share_of_v1"] = seal / v1_us if v1_us else None
    return out


def report(r: dict) -> list[str]:
    lines = [f"target {r['target']}: {r['n_queries']} queries, {r['reps']} reps ({LABEL})"]
    for name in ("resume", "v1_path", "plain_pile"):
        c, u, ch = r[name]["counts"], r[name]["us_per_query"], r[name]["checks"]
        lines.append(f"  {name}: added {c['added']:.1f}, eager sealed {c['eager_sealed']:.1f} "
                     f"in {c['eager_seals']:.2f} seals, reach-only sealed "
                     f"{c['lazy_sealed']:.1f} in {c['lazy_seals']:.2f}, never reached "
                     f"{c['entries_never_reached']:.1f} entries in "
                     f"{c['batches_never_reached']:.3f} batches per query; checks {ch}")
        for p in PILES:
            lines.append(f"    {p:7s} " + "  ".join(
                f"{m} {u[p][m]['median']:.3f}" for m in MODES) + " us/query (median)")
    v1 = r["committed_v1_us_per_query"]
    for name in ("resume", "v1_path"):
        u = r[name]["us_per_query"]
        for m in ("full", "full_counts"):
            lines.append(f"  {name} {m}: current - eager "
                         f"{u['current'][m]['median'] - u['eager'][m]['median']:+.3f} us/query")
    lines.append(f"  seal (adds_seals - adds, eager, resume) {r['seal_us_per_query']:.3f} us/query"
                 f" = {100 * r['seal_share_of_v1']:.2f}% of v1's {v1:.1f} us/query "
                 f"(committed overhead record, another run); resume part "
                 f"{r['committed_resume_part_us']:.2f}, pile_adds part "
                 f"{r['committed_pile_adds_part_us']:.2f} us/query there")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--reps", type=int, default=21)
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--folder", default="pile_split",
                        help="records go to results/<exp>/<folder>/")
    args = parser.parse_args()
    state = code_state()
    ws = open_workspace(load_config(args.config))
    print(f"commit {state['git_sha']}{' (dirty)' if state['git_dirty'] else ''}, "
          f"{ws.config.name}, single thread")
    for t in ws.config.targets:
        r = split(ws, t, args.reps)
        print("\n".join(report(r)))
        if not args.no_record:
            ws.record(ws.config.results_dir / args.folder, f"{t}", kind="pile_split", **r)


if __name__ == "__main__":
    main()
