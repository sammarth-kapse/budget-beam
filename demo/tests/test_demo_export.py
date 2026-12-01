"""The demo export must say what the core, the evaluation code and the committed records
say, pick its queries by their stated rules over every half-B query, and write nowhere but
$BUDGET_BEAM_DATA/demo/."""
import json
import math
import os
import shutil
import stat
from pathlib import Path

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.calibrate import calibrate
from budget_beam.evaluate import verdict
from budget_beam.metrics import tie_aware_recall
from budget_beam.policies import oracle_stops

from demo.encode import decode_path
from demo.export import main
from demo.load import REPO
from demo.methods import METHODS, MethodTable
from demo.picks import PICKS, RULE_TEXT, random_draws
from demo.recorded import AUTHORS, PARETO, recorded

from .conftest import CONFIG


def _rows(ws):
    return np.sort(np.asarray(ws.half_b))


@pytest.fixture(scope="module")
def table(demo_ws):
    return MethodTable(demo_ws, progress=lambda text: None)


@pytest.fixture(scope="module")
def replay(demo_ws, demo_doc, table):
    """Every method's per-query outcome on all half-B queries, by the specs' own replay."""
    traces = demo_ws.test.subset(_rows(demo_ws))
    out = {}
    for key, t in demo_doc["targets"].items():
        target = float(key)
        runs = {}
        for m, e in table.runnable(target).items():
            spec = table.specs[e.curve]
            o = spec.outcome(traces, e.knob)
            runs[m] = {"stop": spec.stop_lists(traces, e.knob), "ndist": o.ndist,
                       "recall": o.recall.astype(np.float64)}
        size = t["fixed_matched"]["list_size"]
        if size is not None and t["fixed_matched"]["budget_beam_in_range"]:
            o = table.specs["fixed"].outcome(traces, size)
            runs["fixed_matched"] = {"stop": np.full(len(traces), size), "ndist": o.ndist,
                                     "recall": o.recall.astype(np.float64)}
        out[key] = runs
    return traces, out


def test_every_half_b_query_is_used_and_none_other(demo_ws, demo_doc):
    meta = demo_doc["meta"]
    assert meta["queries_from"] == "half_b" and meta["n"] == len(demo_ws.half_b)
    stored = np.array([q["test_index"] for q in demo_doc["queries"]])
    assert np.isin(stored, demo_ws.half_b).all() and not np.isin(stored, demo_ws.half_a).any()
    assert not any(meta["split_check"]["shared_rows"].values())
    assert meta["random"]["test_indices"] == random_draws(_rows(demo_ws), 0, 12)


def test_knobs_are_the_half_a_calibration(demo_ws, demo_doc, table):
    traces_a = demo_ws.test.subset(demo_ws.half_a)
    for key, t in demo_doc["targets"].items():
        for m, e in table.runnable(float(key)).items():
            spec = table.specs[e.curve]
            assert t["knobs"][m]["knob"] == calibrate(spec, traces_a, float(key)).knob
        assert t["price"] == t["knobs"]["budget_beam"]["knob"]


def test_tuned_rivals_without_records_are_kept_as_not_run(demo_doc):
    for t in demo_doc["targets"].values():
        for m in ("one_shot_chosen", "one_shot_best"):
            assert t["knobs"][m]["curve"] is None and "no choice record" in t["knobs"][m]["status"]
        assert t["knobs"]["one_shot_cap256"]["curve"] == "one_shot_cap256"
    assert demo_doc["meta"]["rivals_error"]


def test_every_stored_stop_is_the_live_search_stop(demo_ws, demo_doc, table):
    k = demo_ws.config.k
    for q in demo_doc["queries"]:
        row = np.array([q["test_index"]])
        vec = demo_ws.bundle.test[row]
        for key, entries in q["rules"].items():
            for m, e in table.runnable(float(key)).items():
                spec = table.specs[e.curve]
                live = _core.search(demo_ws.graph.core, vec, spec.schedule(e.knob),
                                    spec.build(e.knob), k, 1)
                got = entries[m]
                assert live["final_list"][0] == got["stop"] and live["work"][0, 0] == got["dist"]
                assert live["work"][0, 1] == got["exp"]
                assert tie_aware_recall(live["dists"], demo_ws.bundle.kth_test[row])[0] == \
                    got["recall"]
            assert entries["one_shot_chosen"] is None and entries["one_shot_best"] is None


def test_oracle_stops_at_its_half_a_price(demo_ws, demo_doc):
    grid = np.asarray(demo_ws.config.grid)
    for q in demo_doc["queries"]:
        traces = demo_ws.test.subset(np.array([q["test_index"]]))
        for key, entries in q["rules"].items():
            stage = oracle_stops(traces, demo_doc["targets"][key]["oracle"]["price"])[0]
            assert entries["oracle"]["stop"] == grid[stage]
            assert entries["oracle"]["dist"] == traces.ndist[0, stage]


def test_picks_follow_their_rules_over_all_half_b(demo_ws, demo_doc, replay):
    _, runs_by = replay
    index = _rows(demo_ws)
    for key, t in demo_doc["targets"].items():
        runs = runs_by[key]
        bb, m = runs["budget_beam"], runs.get("fixed_matched")
        every = list(range(len(index)))

        def lower_median(pool, value):
            pool = sorted(pool, key=lambda i: (value(i), index[i]))
            return pool[(len(pool) - 1) // 2] if pool else None

        expected = {"easy": (min(every, key=lambda i: (bb["ndist"][i], index[i])), len(every))}
        if m is not None:
            extra = lambda i: int(bb["ndist"][i]) - int(m["ndist"][i])  # noqa: E731
            later = [i for i in every if bb["stop"][i] > m["stop"][i]]
            gained = [i for i in later if bb["recall"][i] > m["recall"][i]]
            lost = [i for i in every if bb["ndist"][i] > m["ndist"][i]
                    or bb["recall"][i] < m["recall"][i]]
            expected.update(typical=(lower_median(every, lambda i: -extra(i)), len(every)),
                            hard=(lower_median(gained, extra), len(gained)),
                            hard_median=(lower_median(later, extra), len(later)),
                            loss=(lower_median(lost, extra), len(lost)))
        for name in PICKS:
            got = t["picks"][name]
            if name not in expected or expected[name][0] is None:
                assert got is None, (key, name)
                continue
            position, pool = expected[name]
            assert got["test_index"] == index[position] and got["pool"] == pool
            assert got["rule"] == RULE_TEXT[name]
        assert "hard_median" in t["picks"]


def test_path_checkpoints_and_decisions_match_the_traces(demo_ws, demo_doc):
    k, grid = demo_ws.config.k, np.asarray(demo_ws.config.grid)
    for q in demo_doc["queries"]:
        traces = demo_ws.test.subset(np.array([q["test_index"]]))
        path = decode_path(q["path"])
        assert np.array_equal((path["hits"] / k).astype(np.float32), traces.list_recall[0, k:])
        assert np.array_equal(path["ndist"], traces.list_work[0, k:, 0])
        assert np.array_equal(q["checkpoints"]["dist"], traces.work[0, :, 0])
        best = np.array(q["checkpoints"]["best"][:-1], np.float32)
        policy = demo_ws.specs()["budget_beam"].build(1.0)
        scores = _core.scores(policy, traces.feats, traces.work)
        assert np.array_equal(best, scores[0, :-1])
        for key, codes in q["decisions"].items():
            price = np.float32(demo_doc["targets"][key]["price"])
            assert codes[:-1] == "".join("1" if b >= price else "0" for b in best)
            first = codes.find("0")
            assert q["rules"][key]["budget_beam"]["stop"] == grid[first if first >= 0 else -1]


def test_matched_list_size_is_minimal_over_all_half_b(demo_ws, demo_doc, replay):
    traces, runs_by = replay
    k, fixed = demo_ws.config.k, demo_ws.specs()["fixed"]
    for key, t in demo_doc["targets"].items():
        m = t["fixed_matched"]
        needed = np.rint(runs_by[key]["budget_beam"]["recall"] * k).sum()
        at = {s: np.rint(fixed.outcome(traces, s).recall.astype(np.float64) * k).sum()
              for s in range(k, demo_ws.config.grid[-1] + 1)}
        if m["list_size"] is None:
            assert max(at.values()) < needed
            continue
        assert at[m["list_size"]] >= needed
        assert all(at[s] < needed for s in range(k, m["list_size"]))


def _write(root: Path, relative: str, record: dict) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))  # NaN is written as the records write it


def test_recorded_rows_copy_record_values_exactly(tmp_path):
    base = "results/x"
    bb = {"target": 0.95, "target_in_range": True, "time_speedup": [1.33, 1.25, 1.4],
          "baseline": "fixed", "dist_speedup_vs_fixed": [1.39, 1.31, 1.46], "git_sha": "282d174",
          "ms_at_target": 0.114, "other": 1}
    _write(tmp_path, f"{base}/pareto/0.95_budget_beam.json", bb)
    _write(tmp_path, f"{base}/pareto/0.95_patience.json",
           {"target_in_range": False, "time_speedup": None, "dist_speedup_vs_fixed": None,
            "dist_at_target": math.nan, "baseline": "fixed"})
    _write(tmp_path, f"{base}/pareto/0.95_oracle.json",
           {"target_in_range": True, "dist_speedup_vs_fixed": [2.1, 1.9, 2.3]})
    _write(tmp_path, f"{base}/tuned/caps_timed/0.95_one_shot_cap256.json",
           {"target_in_range": True, "tuned": True, "time_speedup": [1.22, 1.13, 1.31],
            "dist_speedup_vs_fixed": [1.2, None, None]})
    _write(tmp_path, f"{base}/tuned/caps/choice_0.95_one_shot.json", {"chosen_cap": 512})
    _write(tmp_path, f"{base}/tuned/caps_timed/v1_vs_one_shot_chosen_0.95_seconds.json",
           {"status": "not timed", "rival": None})
    _write(tmp_path, f"{base}/tuned/caps/v1_vs_one_shot_chosen_0.95_ndist.json",
           {"ratio": [1.06, 1.03, 1.1], "cost": "ndist"})
    _write(tmp_path, f"{base}/tuned/best/choice_0.95_one_shot_best.json",
           {"reached_on_a": True, "chosen_row": "label_oracle97", "chosen_cap": 192,
            "grid": "default"})
    _write(tmp_path, f"{base}/tuned/caps_timed/v1_vs_one_shot_best_0.95_seconds.json",
           {"best_status": "timed", "rival": "one_shot_best_label_oracle97_cap192"})
    _write(tmp_path, f"{base}/tuned/caps_timed/0.95_one_shot_best_label_oracle97_cap192.json",
           {"target_in_range": True, "tuned": True, "time_speedup": [1.333, 1.26, 1.39],
            "dist_speedup_vs_fixed": [1.33, 1.27, 1.38]})
    rec = recorded(tmp_path, "x", 0.95)
    rows = {r["method"]: r for r in rec["rows"]}
    assert set(rows) == set(PARETO) | {"one_shot_cap256", "one_shot_chosen", "one_shot_best"}
    assert set(rows) | {"fixed_matched"} == set(METHODS)
    b = rows["budget_beam"]
    assert b["time"]["ratio"] == bb["time_speedup"] and b["dist"]["ratio"] == bb["dist_speedup_vs_fixed"]
    assert b["time"]["verdict"] == verdict(tuple(bb["time_speedup"])) == "win"
    assert b["copied"]["ms_at_target"] == 0.114 and "other" not in b["copied"]
    assert b["sources"][0]["path"] == f"{base}/pareto/0.95_budget_beam.json"
    assert b["sources"][0]["git_sha"] == "282d174"
    assert rows["patience"]["status"] == "out of range" and rows["patience"]["time"]["ratio"] is None
    assert rows["patience"]["copied"]["dist_at_target"] is None  # NaN written as null
    assert rows["oracle"]["time"] is None and rows["oracle"]["dist"]["ratio"] == [2.1, 1.9, 2.3]
    assert rows["one_shot_cap256"]["dist"]["verdict"] == "unknown" and rows["one_shot_cap256"]["tuned"]
    chosen = rows["one_shot_chosen"]
    assert chosen["status"] == "not timed (cap 512)" and chosen["time"] is None
    assert chosen["counted"]["ratio"] == [1.06, 1.03, 1.1] and chosen["counted"]["verdict"] == "win"
    best = rows["one_shot_best"]
    assert best["time"]["ratio"] == [1.333, 1.26, 1.39] and best["best_row"] == "label_oracle97"
    assert best["timed_row"] == "one_shot_best_label_oracle97_cap192"
    for m in ("one_shot", "one_shot_staged", "recall_target", "fixed"):
        assert rows[m]["status"] == "no record"  # kept, never dropped
    assert rec["authors"] is None


def test_authors_rows_are_copied_and_refusals_kept(tmp_path):
    base = "results/x/baselines"
    _write(tmp_path, f"{base}/darth_0.95.json",
           {"method": "darth", "target_in_range": True, "recall_mean": 0.966,
            "dist_speedup_vs_plain": [1.08, 1.01, 1.19], "time_speedup_vs_plain": [0.87, 0.8, 0.99],
            "refused": None})
    _write(tmp_path, f"{base}/darth_ef1024_0.95.json",
           {"method": "darth", "target_in_range": None, "refused": "needs about 14.7 GiB, above"})
    rec = recorded(tmp_path, "x", 0.95)["authors"]
    rows = {r["method"]: r for r in rec["rows"]}
    assert [r["method"] for r in rec["rows"]] == list(AUTHORS)
    assert rows["darth"]["time"]["ratio"] == [0.87, 0.8, 0.99]
    assert rows["darth"]["copied"]["recall_mean"] == 0.966
    assert rows["darth_ef1024"]["status"] == "refused"
    assert rows["darth_ef1024"]["setting"] == "not the authors' setting"
    assert rows["laet"]["status"] == "no record"


@pytest.mark.skipif(not (REPO / "results/msmarco1m/pareto").is_dir(), reason="no committed records")
def test_committed_records_are_copied_exactly():
    for t in (0.9, 0.95, 0.99):
        rows = {r["method"]: r for r in recorded(REPO, "msmarco1m", t)["rows"]}
        for m in PARETO:
            raw = json.loads((REPO / f"results/msmarco1m/pareto/{t}_{m}.json").read_text())
            if raw.get("target_in_range") and raw.get("dist_speedup_vs_fixed"):
                assert rows[m]["dist"]["ratio"] == raw["dist_speedup_vs_fixed"]
            if m != "oracle" and raw.get("target_in_range") and raw.get("time_speedup"):
                assert rows[m]["time"]["ratio"] == raw["time_speedup"]
        authors = {r["method"]: r for r in recorded(REPO, "msmarco1m", t)["authors"]["rows"]}
        raw = json.loads((REPO / f"results/msmarco1m/baselines/darth_{t}.json").read_text())
        assert authors["darth"]["dist"]["ratio"] == raw["dist_speedup_vs_plain"]
        assert authors["darth"]["copied"]["recall_mean"] == raw["recall_mean"]
    assert recorded(REPO, "msmarco1m_nsg", 0.95)["authors"] is None


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def _set_tree_mode(root: Path, writable: bool) -> None:
    for p in [root, *root.rglob("*")]:
        mode = p.stat().st_mode
        bits = stat.S_IWUSR if writable else 0
        os.chmod(p, (mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH) | bits)


def test_export_on_a_read_only_copy_writes_only_demo(demo_ws, demo_data, config_file,
                                                     tmp_path, monkeypatch):
    copy = tmp_path / "data"
    copy.mkdir()
    bundle = CONFIG["dataset"]["name"]
    for name in (f"{bundle}.npz", f"{bundle}.json"):
        shutil.copy2(demo_data / name, copy / name)
        os.chmod(copy / name, 0o444)
    shutil.copytree(demo_data / CONFIG["name"], copy / CONFIG["name"])
    _set_tree_mode(copy / CONFIG["name"], writable=False)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    before, repo_results = _snapshot(copy), _snapshot(REPO / "results")
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(copy))
    monkeypatch.chdir(cwd)
    try:
        main(["--exp", CONFIG["name"], "--config", str(config_file)])
        after = _snapshot(copy)
    finally:
        _set_tree_mode(copy / CONFIG["name"], writable=True)
    added = set(after) - set(before)
    assert added == {f"demo/{CONFIG['name']}.json"}
    assert {key: after[key] for key in before} == before
    assert not any(cwd.iterdir())
    assert _snapshot(REPO / "results") == repo_results
    doc = json.loads((copy / "demo" / f"{CONFIG['name']}.json").read_text())
    assert all(r["status"] == "no record" or r.get("counted") is not None
               for t in doc["targets"].values() for r in t["recorded"]["rows"])


def test_export_refuses_missing_caches(demo_data, tmp_path, monkeypatch, config_file):
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="never builds caches"):
        main(["--exp", CONFIG["name"], "--config", str(config_file)])
    assert not any(tmp_path.iterdir())


def test_stored_queries_carry_instrumented_checkpoint_times(demo_doc):
    """Every stored query has the plain path's checkpoint times over the whole grid and,
    per target, every method with a stop has its own instrumented run ending there."""
    from demo.probe import PROBE_RUNS
    meta, grid = demo_doc["meta"], demo_doc["meta"]["grid"]
    assert meta["probe"]["runs"] == PROBE_RUNS and "instrumented pass" in meta["probe"]["note"]
    assert "not a recorded result" in meta["probe"]["note"]
    for q in demo_doc["queries"]:
        path = q["probe"]["path"]
        assert path["list"] == grid and len(path["stage_us"]) == len(grid)
        # Each checkpoint is timed as its own run: kept as measured, a dip is named.
        dips = [f"L {grid[i + 1]}" for i, (a, b) in enumerate(zip(path["stage_us"], path["stage_us"][1:]))
                if b < a]
        if dips:
            assert q["probe"]["path_note"].endswith("not monotone at " + ", ".join(dips))
        else:
            assert "path_note" not in q["probe"]
        for key, rules in q["rules"].items():
            times = q["probe"]["targets"][key]
            for m, stop in rules.items():
                if stop is None:
                    assert m not in times, (m, key)
                    continue
                run = times[m]
                assert run["runs"] == PROBE_RUNS and run["list"][-1] <= stop["stop"]
                assert run["stage_us"][-1] <= run["total_us"] and run["p10_us"] <= run["p90_us"]
