"""The demo export must say what the core and the evaluation code say, and write
nowhere but $BUDGET_BEAM_DATA/demo/."""
import json
import os
import shutil
import stat
from pathlib import Path

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.evaluate import paired_ratio_ci, summarize
from budget_beam.metrics import tie_aware_recall
from budget_beam.policies import oracle_stops

from demo.encode import decode_path
from demo.export import main, offline_knob
from demo.load import REPO
from demo.recorded import copy_record
from demo.rules import RULES, specs

from .conftest import CONFIG, N, SEED


def _per_query(doc, target, rule, field):
    return np.array([q["rules"][target][rule][field] for q in doc["queries"]])


def _rows(doc):
    return np.array([q["test_index"] for q in doc["queries"]])


def test_queries_come_from_half_b_only(demo_ws, demo_doc):
    rows = _rows(demo_doc)
    assert len(rows) == N == len(set(rows.tolist()))
    assert np.isin(rows, demo_ws.half_b).all() and not np.isin(rows, demo_ws.half_a).any()
    vectors = demo_ws.bundle.test[rows]
    for other in (demo_ws.bundle.train, demo_ws.bundle.test[demo_ws.half_a]):
        same = (vectors[:, None, :] == other[None, :, :]).all(-1)
        assert not same.any()
    assert demo_doc["meta"]["queries_from"] == "half_b"
    assert demo_doc["meta"]["n"] == N and demo_doc["meta"]["seed"] == SEED
    assert not any(demo_doc["meta"]["split_check"]["shared_rows"].values())


@pytest.mark.parametrize("rule", RULES)
def test_every_stop_is_the_live_search_stop(demo_ws, demo_doc, rule):
    spec, rows = specs(demo_ws)[rule], _rows(demo_doc)
    queries = demo_ws.bundle.test[rows]
    for target, t in demo_doc["targets"].items():
        knob = t["knobs"][rule]["knob"]
        live = _core.search(demo_ws.graph.core, queries, spec.schedule(knob), spec.build(knob),
                            demo_ws.config.k, 1)
        assert np.array_equal(live["final_list"], _per_query(demo_doc, target, rule, "stop"))
        assert np.array_equal(live["work"][:, 0], _per_query(demo_doc, target, rule, "dist"))
        assert np.array_equal(live["work"][:, 1], _per_query(demo_doc, target, rule, "exp"))
        recall = tie_aware_recall(live["dists"], demo_ws.bundle.kth_test[rows])
        assert np.array_equal(recall, _per_query(demo_doc, target, rule, "recall"))
        for i in (0, len(rows) // 2, len(rows) - 1):  # one query alone, same stop
            one = _core.search(demo_ws.graph.core, queries[i:i + 1], spec.schedule(knob),
                               spec.build(knob), demo_ws.config.k, 1)
            assert one["final_list"][0] == demo_doc["queries"][i]["rules"][target][rule]["stop"]


def test_aggregates_equal_evaluate(demo_ws, demo_doc):
    traces = demo_ws.test.subset(_rows(demo_doc))
    rule_specs = specs(demo_ws)
    for target, t in demo_doc["targets"].items():
        outcomes = {r: s.outcome(traces, t["knobs"][r]["knob"]) for r, s in rule_specs.items()}
        for rule, outcome in outcomes.items():
            direct, ours = summarize(outcome, float(target)), t["aggregates"][rule]
            for key in ("recall_mean", "dist_mean", "dist_p99", "expansions_mean",
                        "below_80", "below_target"):
                assert ours[key] == direct[key], key
            ratio = paired_ratio_ci(outcomes["fixed"].ndist, outcome.ndist)
            assert ours["dist_ratio_over_fixed"] == pytest.approx(list(ratio), rel=1e-12)
            calls = rule_specs[rule].model_calls(traces, t["knobs"][rule]["knob"]).mean()
            assert ours["model_calls_mean"] == pytest.approx(calls)
        gap = t["aggregates"]["budget_beam"]["recall_mean"] - t["aggregates"]["fixed"]["recall_mean"]
        assert t["aggregates"]["budget_beam"]["recall_gap_vs_fixed"] == pytest.approx(gap)
        assert t["aggregates"]["budget_beam"]["matched"] == (abs(gap) <= 0.005)
        stops = oracle_stops(traces, t["oracle"]["price"])
        recall = traces.recall[np.arange(len(traces)), stops]
        assert t["aggregates"]["oracle"]["recall_mean"] == pytest.approx(recall.mean())


def test_knobs_are_the_half_a_calibration(demo_ws, demo_doc):
    from budget_beam.calibrate import calibrate
    traces_a = demo_ws.test.subset(demo_ws.half_a)
    for target, t in demo_doc["targets"].items():
        for rule, spec in specs(demo_ws).items():
            assert t["knobs"][rule]["knob"] == calibrate(spec, traces_a, float(target)).knob
        assert t["price"] == t["knobs"]["budget_beam"]["knob"]


def _sorted_pick(pool, key):
    return min(pool, key=key) if pool else None


def test_picks_follow_their_rules(demo_doc):
    for target, t in demo_doc["targets"].items():
        q = [(i, e["test_index"], e["rules"][target]["fixed"], e["rules"][target]["budget_beam"])
             for i, e in enumerate(demo_doc["queries"])]

        def lower_median(pool, value):
            pool = sorted(pool, key=lambda x: (value(x), x[1]))
            return pool[(len(pool) - 1) // 2][0] if pool else None

        saving = lambda x: x[2]["dist"] - x[3]["dist"]  # noqa: E731
        later = [x for x in q if x[3]["stop"] > x[2]["stop"]]
        losses = [x for x in q if x[3]["dist"] > x[2]["dist"] or x[3]["recall"] < x[2]["recall"]]
        hard = _sorted_pick(later, lambda x: (-x[3]["dist"], x[1]))
        easy = _sorted_pick(q, lambda x: (x[3]["dist"], x[1]))
        expected = {"typical": lower_median(q, saving),
                    "hard": None if hard is None else hard[0],
                    "loss": lower_median(losses, lambda x: -saving(x)),
                    "easy": easy[0]}
        for name, position in expected.items():
            got = t["picks"][name]
            assert (got is None) == (position is None), (target, name)
            if got is not None:
                assert got["position"] == position and got["rule"]
                assert got["test_index"] == demo_doc["queries"][position]["test_index"]
        if t["picks"]["loss"] is not None:
            loss = demo_doc["queries"][t["picks"]["loss"]["position"]]["rules"][target]
            assert (loss["budget_beam"]["dist"] > loss["fixed"]["dist"]
                    or loss["budget_beam"]["recall"] < loss["fixed"]["recall"])


def test_path_and_checkpoints_match_the_traces(demo_ws, demo_doc):
    traces, k = demo_ws.test.subset(_rows(demo_doc)), demo_ws.config.k
    grid = np.asarray(demo_ws.config.grid)
    for i, q in enumerate(demo_doc["queries"]):
        path = decode_path(q["path"])
        assert path["list"][0] == k and path["list"][-1] == grid[-1]
        assert np.array_equal((path["hits"] / k).astype(np.float32), traces.list_recall[i, k:])
        assert np.array_equal(path["ndist"], traces.list_work[i, k:, 0])
        assert np.array_equal(path["nexp"], traces.list_work[i, k:, 1])
        assert np.array_equal(q["checkpoints"]["dist"], traces.work[i, :, 0])
        assert q["checkpoints"]["ratio"][-1] == [None] * len(demo_ws.config.horizons)
        best = np.array(q["checkpoints"]["best"][:-1], np.float32)
        ratio = np.array(q["checkpoints"]["ratio"][:-1], np.float32)
        assert np.array_equal(ratio.max(1), best)  # float32 values survive the text
        for target, codes in q["decisions"].items():
            price = np.float32(demo_doc["targets"][target]["price"])
            assert codes[:-1] == "".join("1" if b >= price else "0" for b in best)
            stop = q["rules"][target]["budget_beam"]["stop"]
            first = codes.find("0")
            assert stop == grid[first if first >= 0 else len(grid) - 1]


def test_policy_scores_survive_the_export(demo_ws, demo_doc):
    traces = demo_ws.test.subset(_rows(demo_doc))
    best = _core.scores(specs(demo_ws)["budget_beam"].build(1.0), traces.feats, traces.work)
    exported = np.array([q["checkpoints"]["best"][:-1] for q in demo_doc["queries"]],
                        np.float32)
    assert np.array_equal(exported, best[:, :-1])


def test_recorded_fields_are_copied_verbatim(tmp_path):
    record = {"target": 0.95, "time_speedup": [1.2, 1.1, 1.3], "baseline": "fixed",
              "git_sha": "abc1234", "other": 7}
    relative = Path("results/x/pareto/0.95_budget_beam.json")
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(json.dumps(record))
    copied = copy_record(tmp_path, relative, ("time_speedup", "baseline", "missing_field"))
    assert copied["path"] == str(relative) and copied["time_speedup"] == [1.2, 1.1, 1.3]
    assert copied["git_sha"] == "abc1234" and "other" not in copied
    assert copied["fields_absent"] == ["missing_field"]
    assert copy_record(tmp_path, Path("results/x/none.json"), ()) == {"path": "none"}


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
        main(["--exp", CONFIG["name"], "--n", "40", "--seed", "1", "--config", str(config_file)])
        after = _snapshot(copy)
    finally:
        _set_tree_mode(copy / CONFIG["name"], writable=True)
    added = set(after) - set(before)
    assert added == {f"demo/{CONFIG['name']}.json"}
    assert {key: after[key] for key in before} == before
    assert not any(cwd.iterdir())  # no results/ folder made relative to the cwd
    assert _snapshot(REPO / "results") == repo_results
    doc = json.loads((copy / "demo" / f"{CONFIG['name']}.json").read_text())
    assert doc["meta"]["statement"] == "counted replays at half-A knobs; no time measured"
    assert len(doc["queries"]) == 40
    assert all(r["path"] == "none" for t in doc["targets"].values()
               for r in t["recorded"].values())


def test_export_refuses_missing_caches(demo_data, tmp_path, monkeypatch, config_file):
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="never builds caches"):
        main(["--exp", CONFIG["name"], "--config", str(config_file)])
    assert not any(tmp_path.iterdir())


def test_offline_knob_is_read_from_the_committed_record(tmp_path):
    relative = Path("results/x/offline/0.95_fixed.json")
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(json.dumps({"knob": 103.0, "git_sha": "cedd3e7"}))
    assert offline_knob(tmp_path, "x", 0.95, "fixed", 103.0)["equal"] is True
    assert offline_knob(tmp_path, "x", 0.95, "fixed", 104.0)["equal"] is False
    assert offline_knob(tmp_path, "x", 0.97, "fixed", 103.0) == {"path": "none"}


def _hits(values, k):
    return np.rint(np.asarray(values, np.float64) * k).astype(np.int64)


def test_matched_list_size_is_minimal_and_reaches_budget_beam(demo_ws, demo_doc):
    traces, k = demo_ws.test.subset(_rows(demo_doc)), demo_ws.config.k
    fixed = specs(demo_ws)["fixed"]
    for target, t in demo_doc["targets"].items():
        m = t["fixed_matched"]
        assert m["label"].startswith("fixed ef matched to Budget Beam's recall")
        needed = _hits(_per_query(demo_doc, target, "budget_beam", "recall"), k).sum()
        at = {size: _hits(fixed.outcome(traces, size).recall, k).sum()
              for size in range(k, demo_ws.config.grid[-1] + 1)}
        if m["list_size"] is None:
            assert max(at.values()) < needed and m["status"] == "unreachable"
            assert all(q["rules"][target]["fixed_matched"] is None for q in demo_doc["queries"])
            continue
        size = m["list_size"]
        assert at[size] >= needed and all(at[s] < needed for s in range(k, size))
        assert m["recall_mean"] >= m["budget_beam_recall_mean"]
        if size > k:
            assert m["recall_mean_one_smaller"] < m["budget_beam_recall_mean"]
        shown = _per_query(demo_doc, target, "fixed_matched", "recall")
        assert shown.mean() == pytest.approx(m["recall_mean"])
        assert shown.mean() >= _per_query(demo_doc, target, "budget_beam", "recall").mean() - 1e-12
        live = _core.search(demo_ws.graph.core, demo_ws.bundle.test[_rows(demo_doc)], [size],
                            None, k, 1)
        assert (live["final_list"] == size).all()
        assert np.array_equal(live["work"][:, 0], _per_query(demo_doc, target, "fixed_matched",
                                                              "dist"))
        ratio = paired_ratio_ci(_per_query(demo_doc, target, "fixed_matched", "dist")
                                .astype(np.float64),
                                _per_query(demo_doc, target, "budget_beam", "dist")
                                .astype(np.float64))
        assert m["dist_ratio_over"]["budget_beam"] == pytest.approx(list(ratio), rel=1e-12)
        assert t["knobs"]["fixed"]["knob"] > 0  # the half-A fixed ef is kept beside it


def test_matched_picks_and_losses_follow_their_rules(demo_doc):
    for target, t in demo_doc["targets"].items():
        if t["fixed_matched"]["list_size"] is None:
            assert all(t["picks"][n] is None
                       for n in ("typical_matched", "hard_median", "loss_matched"))
            continue
        q = [(i, e["test_index"], e["rules"][target]["fixed_matched"],
              e["rules"][target]["budget_beam"]) for i, e in enumerate(demo_doc["queries"])]

        def lower_median(pool, value):
            pool = sorted(pool, key=lambda x: (value(x), x[1]))
            return pool[(len(pool) - 1) // 2][0] if pool else None

        extra = lambda x: x[3]["dist"] - x[2]["dist"]  # noqa: E731
        lost = [x for x in q if x[3]["dist"] > x[2]["dist"] or x[3]["recall"] < x[2]["recall"]]
        later = [x for x in q if x[3]["stop"] > x[2]["stop"]]
        expected = {"typical_matched": (lower_median(q, lambda x: -extra(x)), len(q)),
                    "hard_median": (lower_median(later, extra), len(later)),
                    "loss_matched": (lower_median(lost, extra), len(lost))}
        for name, (position, pool) in expected.items():
            got = t["picks"][name]
            assert (got is None) == (position is None), (target, name)
            if got is not None:
                assert got["position"] == position and got["pool"] == pool and got["rule"]
        hard = t["picks"]["hard_median"]
        if hard is not None:
            entry = demo_doc["queries"][hard["position"]]["rules"][target]
            assert entry["budget_beam"]["stop"] > entry["fixed_matched"]["stop"]
        flags = [x[0] for x in q if x[3]["loss_vs_matched"]]
        assert flags == [x[0] for x in lost] and t["fixed_matched"]["losses"] == len(lost)


def test_recorded_rivals_keep_every_ratio_with_its_verdict(tmp_path):
    record = {"target": 0.95, "rival": "a", "ratio": [1.2, 1.1, 1.3], "verdict": "win",
              "vs_each_rule": {"a": [1.2, 1.1, 1.3], "b": [1.0, 0.9, 1.1],
                               "c": [0.8, 0.7, 0.9], "d": [1.1, None, None]}}
    relative = Path("results/x/pareto/vs_rule_0.95_seconds.json")
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(json.dumps(record))
    copied = copy_record(tmp_path, relative, ("rival", "ratio", "verdict", "vs_each_rule"))
    assert copied["vs_each_rule"] == record["vs_each_rule"]
    assert copied["verdicts"]["vs_each_rule"] == {"a": "win", "b": "tie", "c": "loss",
                                                  "d": "unknown"}
