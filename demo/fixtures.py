"""Small fixtures for the UI from the real groups files, plus the edge cases no real
target has (an eligible empty group, both loss flags on one query) and the legacy-count
table; one at_target slice and one saved replay (demo/replays.py). Reads
$BUDGET_BEAM_DATA/demo/groups/ and demo/replays/; writes demo/fixtures/ in the repository.

    PYTHONPATH=python ./.venv/bin/python -m demo.fixtures
    PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --live msmarco1m 0.95 2193 1624 \
        --custom "what is the capital of wisconsin"

--live loads the experiment (as the server does), runs each held-out test index and the
optional typed text through demo.live, and writes each full response as
live_<exp>_<target>_<id>.json (custom: live_<exp>_<target>_custom.json).

    PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --walk msmarco1m 0.95 2193

--walk loads the experiment the same way and writes only the search walk of each test
index (demo.walk, budget_beam and fixed_matched unless --methods says otherwise) as
walk_<exp>_<target>_<id>.json; nothing is timed. Each method's walk carries its
snapshots (its top-k at every completed stage and at its stop).

    PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --curated msmarco1m 0.95

--curated writes only one target of $BUDGET_BEAM_DATA/demo/curated/<exp>.json
(demo.curated) as curated_<exp>_<target>.json.

    PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --ssd

--ssd writes the SSD experiment's fixtures (task K1-b): export_msmarco1m_vamana_ssd_0.95.json
(meta, disk_check and one target of the export), replay_msmarco1m_vamana_ssd_<id>.json and
disk_check_msmarco1m_vamana_ssd.json (copied from results/msmarco1m_vamana_ssd/disk_check/).
The groups slice is written by the default run (SLICES), the live answer by --live.

    PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --embedding

--embedding writes export_<exp>_0.95.json for the three bge-base experiments (task UI-EB,
demo/embedding_fixtures.py): a slice of the real export where it exists, else a
records-only preview (meta.embedding, meta.sections, targets[0.95].recorded).

    PYTHONPATH=python ./.venv/bin/python -m demo.fixtures --loadtest

--loadtest writes the Load Test page's fixtures (task B1): loadtest_recorded.json (the
recorded loaded runs, demo.loadrec, from results/) and loadtest_run_synthetic.json /
loadtest_runs_synthetic.json: the page view and run list of a real-load run on the tests'
synthetic workspace (built in a temporary data folder, tiny loads, 2 workers, every load
level and user count; not a measurement of anything). Task B2 adds
loadtest_run_msmarco1m.json and loadtest_run_gist1m.json, the page views of the two
quiet-machine runs in REAL_LOAD_RUNS (read from $BUDGET_BEAM_DATA/app/loadtest/, run.json
only, nothing there written).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .groups import SCHEMA, legacy_group_count, target_block
from .load import REPO

OUT = REPO / "demo" / "fixtures"
SLICES = (("msmarco1m", "0.95"), ("msmarco1m", "0.97"), ("msmarco1m_nsg", "0.99"),
          ("msmarco1m_vamana", "0.9"), ("gist1m", "0.98"), ("msmarco1m_vamana_ssd", "0.95"))
# Task K1-b: the SSD experiment's fixtures (--ssd); its replay is #2193 where that is a
# test query, else the Hard group's representative at SSD_TARGET.
SSD_EXP, SSD_TARGET, SSD_REPLAY = "msmarco1m_vamana_ssd", "0.95", 2193
AT_TARGET_SLICE = ("msmarco1m", "0.95")
REPLAY = ("msmarco1m", 2193)  # a Hard query at 0.95 (the Live Search sample)
# The real-load runs the Load Test page shows (task B2; both complete, made at c220cf1).
REAL_LOAD_RUNS = (("msmarco1m", "20261121-104315"), ("gist1m", "20261121-121844"))


def _ratio(a, b, draws=2000, seed=0):
    from budget_beam.evaluate import paired_ratio_ci
    return paired_ratio_ci(a, b, draws, seed)


def edge_cases() -> dict:
    def run(stop, nd, rec):
        return {"stop": np.array(stop), "ndist": np.array(nd), "nexp": np.array(nd) // 10,
                "recall": np.array(rec, float), "calls": np.zeros(len(stop), int)}
    ids = np.array([5, 9, 12, 20])
    both = target_block(ids, {"budget_beam": run([64, 96, 16, 16], [900, 1500, 100, 120],
                                                 [0.8, 1.0, 1.0, 1.0]),
                              "fixed_matched": run([40] * 4, [500] * 4, [0.9, 0.7, 1.0, 1.0])},
                        ["fixed_matched", "budget_beam"],
                        {"budget_beam_in_range": True, "list_size": 40},
                        np.array([3, 1, 4, 2]), np.array([False, True, False, False]), _ratio)
    empty = target_block(np.arange(8) * 3, {"budget_beam": run([16] * 8, [100] * 8, [1.0] * 8),
                                            "fixed_matched": run([40] * 8, [300] * 8,
                                                                 [1.0] * 8)},
                         ["fixed_matched", "budget_beam"],
                         {"budget_beam_in_range": True, "list_size": 40}, np.arange(8),
                         np.zeros(8, bool), _ratio)
    return {"schema": SCHEMA, "synthetic": True,
            "note": "toy arrays through demo.groups.target_block; not data",
            "both_flags_and_overlap": both, "eligible_empty": empty}


LEGACY = [
    ("D3+ export, match available, hard pick null", {"n": 2500, "picks": ["hard"]},
     {"fixed_matched": {"budget_beam_in_range": True, "list_size": 100, "losses": 3},
      "picks": {"hard": None, "loss": {"pool": 3}}}, "hard"),
    ("loss pool preferred over fixed_matched.losses", {"n": 2500, "picks": ["hard"]},
     {"fixed_matched": {"budget_beam_in_range": True, "list_size": 100, "losses": 22},
      "picks": {"loss": {"pool": 19}}}, "more_work_or_lower_recall"),
    ("losses fallback when the loss pick is null", {"n": 2500, "picks": ["hard"]},
     {"fixed_matched": {"budget_beam_in_range": True, "list_size": 100, "losses": 0},
      "picks": {"loss": None}}, "more_work_or_lower_recall"),
    ("out of range with a numeric list size", {"n": 2500, "picks": ["hard"]},
     {"fixed_matched": {"budget_beam_in_range": False, "list_size": 1012, "losses": 7},
      "picks": {"hard": None}}, "hard"),
    ("pre-D3 export (no meta.picks)", {"n": 500},
     {"fixed_matched": {"budget_beam_in_range": True, "list_size": 100},
      "picks": {"hard": None}}, "hard"),
    ("Easy before bb.groups/1", {"n": 2500, "picks": ["hard"]},
     {"fixed_matched": {"budget_beam_in_range": True, "list_size": 100}, "picks": {}}, "easy"),
]


def live_fixtures(exp: str, target: str, ids: list[int], custom: str | None) -> None:
    from .live import Live
    live = Live(exp, progress=print)
    OUT.mkdir(parents=True, exist_ok=True)
    print("capabilities:", json.dumps(live.capabilities()))
    for i in ids:
        got = live.query(target, i)
        out = OUT / f"live_{exp}_{target}_{i}.json"
        out.write_text(json.dumps(got, indent=1))
        top = got["results"]["budget_beam"]["list"][:3]
        print(f"{out.name}: matches_export {got['matches_export']}; budget_beam recall "
              f"{got['results']['budget_beam']['recall']}; top ids {[r['id'] for r in top]}; "
              f"text {got['text']['status']}")
    if custom:
        status = live.custom_status()
        if status["status"] != "available":
            print(f"typed search unavailable: {status['reason']}")
            return
        got = live.custom(target, custom)
        out = OUT / f"live_{exp}_{target}_custom.json"
        out.write_text(json.dumps(got, indent=1))
        print(f"{out.name}: budget_beam recall {got['results']['budget_beam']['recall']}")


def walk_fixtures(exp: str, target: str, ids: list[int], methods: str | None) -> None:
    from .live import Live
    from .walk import Walker
    walker = Walker(Live(exp, progress=print))
    OUT.mkdir(parents=True, exist_ok=True)
    for i in ids:
        got = walker.walk(target, methods, test_index=i)
        out = OUT / f"walk_{exp}_{target}_{i}.json"
        out.write_text(json.dumps(got, separators=(",", ":")))
        runs = {m: (w["stop"]["final_list"], w["n_expanded"], w["stop"]["dist"],
                    w["topk"]["hits"]) if w["status"] == "run" else w["status"]
                for m, w in got["methods"].items()}
        print(f"{out.name}: {out.stat().st_size:,} bytes; {len(got['nodes'])} nodes, "
              f"{len(got['edges'])} edges; (stop, expanded, distances, hits) {runs}")


def curated_fixture(exp: str, target: str) -> None:
    from budget_beam.config import data_dir
    path = data_dir() / "demo" / "curated" / f"{exp}.json"
    if not path.exists():
        raise SystemExit(f"{path} not generated: PYTHONPATH=python ./.venv/bin/python -m "
                         f"demo.curated --exp {exp}")
    doc = json.loads(path.read_text())
    doc["targets"] = {target: doc["targets"][target]}
    doc["meta"]["fixture"] = f"one target ({target}) of {path.name}; every other field as is"
    out = OUT / f"curated_{exp}_{target}.json"
    out.write_text(json.dumps(doc, indent=1))
    t = doc["targets"][target]
    print(f"{out.name}: " + ", ".join(f"{g} {b['count']}" for g, b in t["groups"].items())
          + f"; all {t['all']['count']}; first {t['all']['ids'][:3]}")


def ssd_fixtures() -> list[str]:
    """The SSD experiment's export slice (meta, disk_check and one target, the stored
    queries left out), one saved replay and the disk_check block, copied as they are."""
    from budget_beam.config import data_dir
    from .ssd import disk_check_block
    written = []
    path = data_dir() / "demo" / f"{SSD_EXP}.json"
    if not path.exists():
        raise SystemExit(f"{path} not generated: PYTHONPATH=python ./.venv/bin/python -m "
                         f"demo.export --exp {SSD_EXP}")
    doc = json.loads(path.read_text())
    stored = [q["test_index"] for q in doc["queries"]]
    sliced = {"meta": {**doc["meta"], "fixture": f"meta, disk_check and target {SSD_TARGET} of "
                       f"{path.name}; queries[] left out ({len(stored)} stored: {stored})"},
              "disk_check": doc["disk_check"], "targets": {SSD_TARGET: doc["targets"][SSD_TARGET]}}
    out = OUT / f"export_{SSD_EXP}_{SSD_TARGET}.json"
    out.write_text(json.dumps(sliced, indent=1))
    written.append(out.name)
    groups = json.loads((data_dir() / "demo" / "groups" / f"{SSD_EXP}.json").read_text())
    pick = SSD_REPLAY if SSD_REPLAY in groups["test_index"] else \
        groups["targets"][SSD_TARGET]["groups"]["hard"]["representative"]["test_index"]
    replay = data_dir() / "demo" / "replays" / SSD_EXP / f"{pick}.json"
    if replay.exists():
        out = OUT / f"replay_{SSD_EXP}_{pick}.json"
        out.write_text(replay.read_text())
        written.append(out.name)
    else:
        print(f"skip the SSD replay fixture: {replay} not generated")
    out = OUT / f"disk_check_{SSD_EXP}.json"
    out.write_text(json.dumps(disk_check_block(REPO, SSD_EXP), indent=1))
    written.append(out.name)
    return written


def loadtest_fixtures() -> None:
    import os
    import tempfile
    from budget_beam.config import data_dir
    from demo.loadrec import recorded
    from demo.loadview import run_view
    OUT.mkdir(parents=True, exist_ok=True)
    rec = recorded(REPO)
    (OUT / "loadtest_recorded.json").write_text(json.dumps(rec, separators=(",", ":")))
    written = ["loadtest_recorded.json"]
    for exp, run_id in REAL_LOAD_RUNS:
        folder = data_dir() / "app" / "loadtest" / exp / run_id
        if not (folder / "run.json").is_file():
            print(f"skip loadtest_run_{exp}.json: {folder} not found")
            continue
        view = run_view(folder)
        view["fixture"] = (f"page view of $BUDGET_BEAM_DATA/app/loadtest/{exp}/{run_id} "
                           "(run.json only), as GET /api/loadtest/runs/"
                           f"{exp}/{run_id} returns it; a real run on this laptop")
        (OUT / f"loadtest_run_{exp}.json").write_text(json.dumps(view, separators=(",", ":")))
        written.append(f"loadtest_run_{exp}.json")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["BUDGET_BEAM_DATA"] = str(Path(tmp) / "data")
        from budget_beam.experiments.setup import ExperimentConfig, open_workspace
        from demo import loadmeasure, realload
        from demo.loadplan import Plan
        from demo.loadview import SCHEMA, list_runs, run_view
        from demo.quiet import quiet_check
        from demo.tests.conftest import CONFIG
        ws = open_workspace(ExperimentConfig(**CONFIG))
        repo = Path(tmp) / "repo"
        caps = repo / "results" / CONFIG["name"] / "tuned" / "caps"
        caps.mkdir(parents=True)
        (caps / "choice_0.95_one_shot.json").write_text(json.dumps({"chosen_cap": 128}))

        def quiet(when):
            check = quiet_check(when)
            check.update(busy_processes=[], running={k: [] for k in check["running"]},
                         fixture_note="process lists removed from the fixture")
            return check

        loadmeasure.CAPACITY_N = 3000
        plan = Plan(experiment=CONFIG["name"], target=0.95, workers=2, load_gain=0.5,
                    warmup=0.1, seconds=0.3, closed_seconds=0.2, repeats=3, idle=0.05,
                    not_quiet=True, run_id="synthetic")
        root = Path(tmp) / "data" / "app" / "loadtest"
        folder = realload.run(ws, plan, repo=repo, root=root, quiet=quiet)
        view = run_view(folder)
        view["fixture"] = ("synthetic workspace of the tests (6,000 vectors), tiny loads, 2 "
                           "workers; one_shot_chosen's cap 128 comes from a stand-in choice "
                           "record written for the fixture. Shape only: not a measurement.")
        (OUT / "loadtest_run_synthetic.json").write_text(json.dumps(view, indent=1))
        runs = {"schema": SCHEMA, "root": "$BUDGET_BEAM_DATA/app/loadtest",
                "runs": list_runs(root, realload.NAME, realload.RUN_ID)}
        (OUT / "loadtest_runs_synthetic.json").write_text(json.dumps(runs, indent=1))
        written += ["loadtest_run_synthetic.json", "loadtest_runs_synthetic.json"]
    for name in written:
        print(f"{name}: {(OUT / name).stat().st_size:,} bytes")


def main(argv: list[str] | None = None) -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--live", nargs="+", metavar="EXP TARGET ID",
                        help="experiment, target, then held-out test indices")
    parser.add_argument("--custom", help="typed text to run after the held-out queries")
    parser.add_argument("--walk", nargs="+", metavar="EXP TARGET ID",
                        help="experiment, target, then test indices: search walks only")
    parser.add_argument("--methods", help="methods for --walk, comma-separated")
    parser.add_argument("--curated", nargs=2, metavar=("EXP", "TARGET"),
                        help="one target of the curated lists only")
    parser.add_argument("--ssd", action="store_true",
                        help=f"the SSD experiment's export slice, replay and disk_check block")
    parser.add_argument("--embedding", action="store_true",
                        help="the bge-base experiments' export slices (task UI-EB)")
    parser.add_argument("--loadtest", action="store_true",
                        help="the Load Test page's fixtures only (recorded rows and a "
                             "synthetic real-load run)")
    args = parser.parse_args(argv)
    if args.ssd:
        print("wrote", ", ".join(ssd_fixtures()))
        return
    if args.embedding:
        from .embedding_fixtures import write_all
        print("wrote", ", ".join(write_all(OUT)))
        return
    if args.loadtest:
        loadtest_fixtures()
        return
    if args.curated:
        curated_fixture(*args.curated)
        return
    if args.walk:
        if len(args.walk) < 3:
            raise SystemExit("--walk needs an experiment, a target and a test index")
        walk_fixtures(args.walk[0], args.walk[1], [int(i) for i in args.walk[2:]],
                      args.methods)
        return
    if args.live:
        if len(args.live) < 2:
            raise SystemExit("--live needs an experiment and a target")
        live_fixtures(args.live[0], args.live[1], [int(i) for i in args.live[2:]], args.custom)
        return
    from budget_beam.config import data_dir
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    for exp, key in SLICES:
        path = data_dir() / "demo" / "groups" / f"{exp}.json"
        if not path.exists():
            print(f"skip {exp} {key}: {path} not generated")
            continue
        doc = json.loads(path.read_text())
        doc["targets"] = {key: doc["targets"][key]}
        doc["meta"]["fixture"] = f"one target ({key}) of {path.name}; every other field as is"
        out = OUT / f"groups_{exp}_{key}.json"
        out.write_text(json.dumps(doc, separators=(",", ":")))
        written.append(out.name)
    exp, key = AT_TARGET_SLICE
    path = data_dir() / "demo" / "groups" / f"{exp}.json"
    if path.exists():
        doc = json.loads(path.read_text())
        keep = ("id", "label", "status", "count", "time", "at_target")
        out = OUT / f"groups_at_target_{exp}_{key}.json"
        out.write_text(json.dumps(
            {"schema": doc["schema"], "fixture": f"groups[g].at_target of {path.name} at {key}"
             " (members, means and vs_fixed_matched left out); every other value as is",
             "meta": {k: doc["meta"][k] for k in ("experiment", "time", "at_target")},
             "checks": doc["meta"]["checks"]["at_target"], "target": key,
             "groups": {g: {k: v[k] for k in keep}
                        for g, v in doc["targets"][key]["groups"].items()}}, indent=1))
        written.append(out.name)
    exp, test_index = REPLAY
    path = data_dir() / "demo" / "replays" / exp / f"{test_index}.json"
    if path.exists():
        out = OUT / f"replay_{exp}_{test_index}.json"
        out.write_text(path.read_text())
        written.append(out.name)
    else:
        print(f"skip the replay fixture: {path} not generated (demo.replays --exp {exp})")
    (OUT / "groups_edge_cases.json").write_text(json.dumps(edge_cases(), indent=1))
    cases = [{"case": c, "meta": m, "target": t, "group": g,
              "expected": legacy_group_count({"meta": m, "targets": {"0.95": t}}, "0.95", g)}
             for c, m, t, g in LEGACY]
    (OUT / "groups_legacy_cases.json").write_text(json.dumps(cases, indent=1))
    print("wrote", ", ".join(written + ["groups_edge_cases.json", "groups_legacy_cases.json"]))


if __name__ == "__main__":
    main()
