"""The real-load runner (task B1) on the synthetic workspace, with tiny loads: a complete
folder whose numbers recompute from its npz files, plan-only writes nothing, an existing
folder or a machine that is not quiet is refused, a live-replay mismatch stops the run and
leaves it incomplete, matched knobs only ever add work, an overloaded run is flagged."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from budget_beam.calibrate import calibrate
from budget_beam.experiments.loaded import RecallMismatch, matched_knob as loaded_matched
from budget_beam.policies import OneShot

from demo import loadmeasure as M
from demo import loadrule as L
from demo import loadplan as P
from demo import realload as R
from demo.loadview import MEASURES, list_runs, run_view

TARGET = 0.95  # on this tiny graph fixed ef at 0.97 returns every neighbour (test_loaded)


def fake_quiet(when):
    return {"when": when, "ok_to_start": True, "not_ok_because": [], "load_average_1m": 0.5,
            "busy_processes": [], "running": {}, "power_source": "AC Power"}


def tiny(run_id, **kw):
    return P.Plan(**{**dict(experiment="demo_unit", target=TARGET, workers=2, load_gain=0.5,
                            levels=(0.5, 2.5), clients=(1, 3), warmup=0.05, seconds=0.15,
                            closed_seconds=0.1, repeats=2, idle=0.0, run_id=run_id), **kw})


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """A stand-in repository holding one tuned_caps choice record for the synthetic space."""
    root = tmp_path_factory.mktemp("repo")
    folder = root / "results" / "demo_unit" / "tuned" / "caps"
    folder.mkdir(parents=True)
    (folder / f"choice_{TARGET}_one_shot.json").write_text(json.dumps({"chosen_cap": 128}))
    return root


@pytest.fixture(scope="module")
def complete(demo_ws, repo, tmp_path_factory):
    root = tmp_path_factory.mktemp("loadtest")
    # The production n (CAPACITY_N, 30,000 requests, about 0.25 s here). At 3,000 (about
    # 24 ms) a slowdown elsewhere on the machine during the capacity runs could cut fixed ef's
    # capacity, and every open-loop rate with it, so far that load 2.5 was not overloaded
    # (seen once in `make test-app`).
    folder = R.run(demo_ws, tiny("full"), progress=lambda s: None, repo=repo, root=root,
                   quiet=fake_quiet)
    return root, folder


def test_complete_folder_recomputes_from_its_npz_files(complete, demo_ws):
    root, folder = complete
    doc = json.loads((folder / "run.json").read_text())
    assert doc["status"] == "complete" and doc["schema"] == "bb.loadtest/1"
    assert doc["label"].startswith("this laptop, real load")
    for key in ("config", "git_sha", "git_dirty", "chip", "date", "plan", "quiet_checks"):
        assert key in doc
    ran = {m for m, d in doc["methods"].items() if d["status"] == "run"}
    assert ran == {"fixed", "budget_beam", "budget_beam+load_control", "one_shot",
                   "one_shot_chosen"}
    assert doc["methods"]["one_shot_chosen"]["cap"] == 128
    plan = doc["plan"]
    assert len(doc["runs"]) == len(ran) * plan["repeats"] * (len(plan["levels"]) +
                                                              len(plan["clients"]))
    k = demo_ws.config.k
    for r in doc["runs"]:
        with np.load(folder / r["file"]) as z:
            arrays = {key: z[key] for key in z.files}
        assert "ids" not in arrays
        rate = doc["open_loop_rates_per_s"][str(r["load"])] if r["kind"] == "open_loop" else None
        values, reasons, quantiles = M.measures(arrays, r["kind"], *r["window"], k, rate)
        assert values == r["measures"] and reasons == r["reasons"]
        assert quantiles == r["latency_quantiles_ms"] and len(quantiles) == 101
        if r["method"] != "budget_beam+load_control":
            assert r["checks"]["live_equals_replay"].startswith("equal")
        if r["kind"] == "closed_loop":
            assert r["checks"]["max_in_flight"] <= r["clients"]
            assert values["rate_per_s"] is None and "rate_per_s" in reasons
    # equal recall: every method without load control at least fixed ef on the counted
    # open-loop requests of every level and repeat
    for r in doc["runs"]:
        if r["kind"] == "open_loop" and r["method"] not in ("budget_beam+load_control",):
            assert r["measures"]["recall_gap_vs_fixed"] >= 0, r["method"]
    assert not list(folder.glob("*.tmp"))


def test_view_and_list_are_small_and_keep_every_key(complete):
    root, folder = complete
    view = run_view(folder)
    assert len(json.dumps(view)) < 1_000_000
    assert [m["id"] for m in view["methods"]] == ["budget_beam", "budget_beam+load_control",
                                                  "one_shot_chosen", "one_shot", "fixed"]
    for kind, key in (("open_loop", "load"), ("closed_loop", "clients")):
        for mid, points in view[kind]["series"].items():
            assert [p[key] for p in points] == sorted(p[key] for p in points)
            for p in points:
                for f in MEASURES:
                    assert f in p and (p[f] is not None or f in p["reasons"]), (mid, f)
    assert all(p["overloaded"] for p in view["open_loop"]["series"]["fixed"] if p["load"] == 2.5)
    assert view["capacity"]["fixed"]["median_per_s"] > 0
    listed = list_runs(root, R.NAME, R.RUN_ID)
    assert [(r["exp"], r["run_id"], r["status"]) for r in listed] == [("demo_unit", "full",
                                                                       "complete")]
    assert len(json.dumps(listed)) < 5000


def test_existing_folder_and_a_busy_machine_are_refused(complete, demo_ws, repo):
    root, _ = complete
    with pytest.raises(R.Refused, match="never overwritten"):
        R.run(demo_ws, tiny("full"), progress=lambda s: None, repo=repo, root=root,
              quiet=fake_quiet)
    busy = lambda when: {**fake_quiet(when), "ok_to_start": False,
                         "not_ok_because": ["on battery"]}
    with pytest.raises(R.Refused, match="not quiet"):
        R.run(demo_ws, tiny("busy"), progress=lambda s: None, repo=repo, root=root, quiet=busy)
    assert not (root / "demo_unit" / "busy").exists()
    with pytest.raises(R.Refused, match="workers"):
        R.run(demo_ws, tiny("many", workers=R.max_workers() + 1), progress=lambda s: None,
              repo=repo, root=root, quiet=fake_quiet)


def test_plan_only_writes_nothing(demo_ws, repo, tmp_path, capsys):
    before = sorted(p for p in Path(tmp_path).rglob("*"))
    info = R.plan_only(demo_ws, tiny("plan"), repo=repo, guess=50_000.0)
    R.print_plan(info)
    assert info["estimate"]["available"] and info["estimate"]["total_seconds"] > 0
    assert sorted(p for p in Path(tmp_path).rglob("*")) == before
    assert "run time" in capsys.readouterr().out
    assert not R.plan_only(demo_ws, tiny("plan"), repo=repo)["estimate"]["available"]


def test_a_live_replay_mismatch_stops_the_run_incomplete(demo_ws, repo, tmp_path,
                                                         monkeypatch):
    real = M.Served.check_method

    def broken(self, m):
        out = real(self, m)
        if m.id == "fixed" and self.expected:  # after matching: the runs' expectations
            out["hits"] = out["hits"].copy()
            out["hits"][:] += 1
        return out

    monkeypatch.setattr(M.Served, "check_method", broken)
    monkeypatch.setattr(M, "CAPACITY_N", 3000)
    with pytest.raises(M.CheckFailed, match="live equals replay"):
        R.run(demo_ws, tiny("broken"), progress=lambda s: None, repo=repo, root=tmp_path,
              quiet=fake_quiet)
    doc = json.loads((tmp_path / "demo_unit" / "broken" / "run.json").read_text())
    assert doc["status"] == "incomplete" and "live equals replay" in doc["failed_check"]
    assert run_view(tmp_path / "demo_unit" / "broken")["status"] == "incomplete"


def test_interrupted_running_run_is_listed_incomplete(tmp_path):
    folder = tmp_path / "demo_unit" / "gone"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps({"status": "running", "pid": 2**22 + 12345,
                                                 "plan": {}, "methods": {}}))
    (row,) = list_runs(tmp_path, R.NAME, R.RUN_ID)
    assert row["status"] == "incomplete" and "interrupted" in row["status_reason"]


def test_matched_knob_only_adds_work_on_every_spec(demo_ws):
    traces_a, traces_b = demo_ws.test.subset(demo_ws.half_a), demo_ws.test.subset(demo_ws.half_b)
    k, n = demo_ws.config.k, len(traces_b)
    specs = dict(demo_ws.specs())
    specs["one_shot_cap128"] = OneShot(demo_ws.config.search, demo_ws.models, max_list=128)
    fixed = specs.pop("fixed")
    fixed_hits = np.rint(fixed.outcome(traces_b, calibrate(fixed, traces_a, TARGET).knob)
                         .recall * k)
    plans = [np.random.default_rng(s).integers(0, n, 5000) for s in range(3)]
    for name, spec in specs.items():
        knobs = spec.knobs()
        start = P._nearest(spec, calibrate(spec, traces_a, TARGET).knob)
        try:
            knob = P.matched_knob(spec, traces_b, start, fixed_hits, plans)
        except RecallMismatch:
            continue
        assert np.flatnonzero(knobs == knob)[0] >= np.flatnonzero(knobs == start)[0], name
        hits = np.rint(spec.outcome(traces_b, knob).recall * k)
        assert all(hits[p].sum() >= fixed_hits[p].sum() for p in plans), name
        assert spec.outcome(traces_b, knob).ndist.mean() >= \
            spec.outcome(traces_b, start).ndist.mean() - 1e-9 or knob == start, name
        if name == "budget_beam":  # the same knob as the loaded step's own rule
            assert knob == loaded_matched(spec, traces_b, start, fixed_hits, plans)


def test_skipped_methods_keep_their_reason(demo_ws, tmp_path):
    (tmp_path / "results/demo_unit/tuned/caps").mkdir(parents=True)
    (tmp_path / f"results/demo_unit/tuned/caps/choice_{TARGET}_one_shot.json").write_text(
        json.dumps({"chosen_cap": None}))
    methods = P.build_methods(demo_ws, tiny("x", load_gain=0.0), tmp_path)
    assert methods["one_shot_chosen"].status == "skipped"
    assert "no cap chosen" in methods["one_shot_chosen"].reason
    assert "load_gain 0" in methods["budget_beam+load_control"].reason
    missing = P.build_methods(demo_ws, tiny("x"), tmp_path / "nowhere")
    assert "no tuned_caps record" in missing["one_shot_chosen"].reason
    with pytest.raises(ValueError, match="fixed"):
        tiny("x", methods=("budget_beam",))


def _stored_copy(folder: Path, tmp: Path, edit) -> Path:
    """A copy of a run folder's run.json (only) with `edit(doc)` applied: a stored run."""
    doc = json.loads((folder / "run.json").read_text())
    edit(doc)
    out = tmp / "demo_unit" / "edited"
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps(doc))
    return out


def test_overload_floor_on_stored_thirds(complete, tmp_path):
    """Task B2: a microsecond-scale growth of the queue is not overloaded; a real collapse
    is; stored runs (rule version 1) are re-derived in the view, the stored flag kept."""
    _, folder = complete
    assert L.overload(1000.0, 1000.0, 0.001, 0.004, 0.2) == (False, [])
    flag, why = L.overload(1000.0, 1000.0, 0.1, 5.0, 0.2)
    assert flag and "mean service time" in why[0]
    assert L.overload(900.0, 1000.0, None, None, 0.2)[0]
    picked = {}

    def edit(doc):
        opens = [r for r in doc["runs"] if r["kind"] == "open_loop"]
        tiny, big = opens[0], opens[1]
        for r, (first, last) in ((tiny, (0.001, 0.004)), (big, (0.1, 5.0))):
            m = r["measures"]
            m.pop("overload_rule")
            m.update(queue_wait_ms_first_third=first, queue_wait_ms_last_third=last,
                     service_ms_mean=0.2, throughput_per_s=m["rate_per_s"], overloaded=True)
        tiny["measures"]["overloaded"], big["measures"]["overloaded"] = True, False
        picked.update(tiny=tiny["n"], big=big["n"])

    view = run_view(_stored_copy(folder, tmp_path, edit))
    runs = {r["n"]: r for r in view["runs"]}
    tiny, big = runs[picked["tiny"]], runs[picked["big"]]
    assert tiny["overloaded"] is False and tiny["overloaded_as_stored"] is True
    assert tiny["overload_rule_as_stored"] == 1 and tiny["overloaded_because"] == []
    assert big["overloaded"] is True and big["overloaded_as_stored"] is False
    rule = view["overload_rule"]
    assert rule["version"] == L.OVERLOAD_RULE_VERSION == 2 and rule["stored_versions"] == [1, 2]
    assert {c["n"] for c in rule["changed_runs"]} == {picked["tiny"], picked["big"]}
    # new runs carry the rule version, and their stored flag is the view's
    fresh = run_view(folder)
    assert fresh["overload_rule"]["changed_runs"] == []
    assert all(r["overload_rule_as_stored"] == 2 for r in fresh["runs"] if r["kind"] == "open_loop")


def test_load_control_capacity_not_comparable_and_ratios(complete):
    _, folder = complete
    view = run_view(folder)
    cap, ratios = view["capacity"], view["ratios"]
    lc = cap["budget_beam+load_control"]
    assert lc["median_per_s"] > 0 and lc["comparable"] is False
    assert lc["comparable_reason"] == ("load control shortens searches when the queue is long, "
                                       "so this is not its capacity at equal recall")
    assert all(c["comparable"] for m, c in cap.items() if m != "budget_beam+load_control")
    assert set(ratios["capacity_vs_fixed"]) == set(cap) - {"fixed"}
    assert set(ratios["budget_beam_capacity_vs"]) == set(cap) - {"budget_beam"}
    for block in (ratios["capacity_vs_fixed"], ratios["budget_beam_capacity_vs"]):
        r = block["budget_beam+load_control"]
        assert r["value"] is None and r["reason"] == lc["comparable_reason"]
    r = ratios["capacity_vs_fixed"]["budget_beam"]
    assert r["numerator"] == {"method": "budget_beam", "field": "capacity.budget_beam.median_per_s",
                              "value": cap["budget_beam"]["median_per_s"]}
    assert r["denominator"]["value"] == cap["fixed"]["median_per_s"]
    assert r["value"] == pytest.approx(cap["budget_beam"]["median_per_s"] /
                                       cap["fixed"]["median_per_s"], rel=1e-5)
    back = ratios["budget_beam_capacity_vs"]["one_shot"]
    assert back["value"] == pytest.approx(cap["budget_beam"]["median_per_s"] /
                                          cap["one_shot"]["median_per_s"], rel=1e-5)
    assert view["closed_loop"]["note"] == ("N users each waiting; do not compare these "
                                           "milliseconds with the timetable view")


def test_default_run_is_the_latest_complete_per_experiment(tmp_path):
    def put(exp, run_id, status, started, pid=None):
        folder = tmp_path / exp / run_id
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(
            {"status": status, "started": started, "pid": pid, "plan": {}, "methods": {}}))

    put("demo_unit", "a", "complete", "2026-11-21T10:00:00")
    put("demo_unit", "b", "complete", "2026-11-21T11:00:00")
    put("demo_unit", "c", "running", "2026-11-21T12:00:00", pid=os.getpid())
    put("demo_unit", "d", "incomplete", "2026-11-21T13:00:00")
    put("other", "x", "running", "2026-11-21T09:00:00", pid=os.getpid())
    rows = {(r["exp"], r["run_id"]): r for r in list_runs(tmp_path, R.NAME, R.RUN_ID)}
    assert {k: (r["status"], r["default"]) for k, r in rows.items()} == {
        ("demo_unit", "a"): ("complete", False), ("demo_unit", "b"): ("complete", True),
        ("demo_unit", "c"): ("running", False), ("demo_unit", "d"): ("incomplete", False),
        ("other", "x"): ("running", False)}
