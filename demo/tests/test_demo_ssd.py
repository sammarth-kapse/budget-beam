"""Task K1-b: the app's data for an SSD experiment (storage: ssd, DECISIONS 69).

Counted fields equal the source experiment's exactly; time comes from the SSD session;
sections with no records say "not run for this graph"; the SSD row of the Overview and
the disk_check block are copied from the committed records."""
import dataclasses
import json

import numpy as np
import pytest
import yaml

from budget_beam import _core
from budget_beam.experiments.setup import ExperimentConfig, open_workspace
from budget_beam.records import resolved
from budget_beam.ssd_nodes import FILE, write_nodes

from demo import export as E
from demo import groups as G
from demo.live import Live
from demo.load import REPO, required_caches
from demo.probe import NO_SSD_PATH, ProbeMismatch, on_ssd, probe, timed_session
from demo.recorded import recorded
from demo.ssd import (CountedMismatch, check_export, check_groups, check_replay,
                      disk_check_block, source_config)
from demo.wording import NOT_RUN_FOR_GRAPH, SSD_NOTE

SOURCE = dict(name="demo_vamana",
              dataset=dict(name="synth_demo_unit", source="synthetic", n_base=6000,
                           n_train=1200, n_test=600, dim=32),
              graph=dict(kind="vamana", r=64, build_l=100, alpha=1.2),
              timing=dict(reps=2, max_queries=300), threads=1)
SSD = dict(SOURCE, name="demo_vamana_ssd", graph_from="demo_vamana", storage="ssd")
SSD_EXP = "msmarco1m_vamana_ssd"


@pytest.fixture(scope="module")
def ssd_setup(demo_data, tmp_path_factory):
    """The source workspace, its export and groups, the node file and the SSD config."""
    work = tmp_path_factory.mktemp("ssd_cwd")
    read = work / "results" / "ssd" / "read_4k.json"
    read.parent.mkdir(parents=True)
    read.write_text(json.dumps({"t_read_ms_mean": 0.065, "t_read_ms_p50": 0.065,
                                "cache_bypassed": True, "date": "2026-11-15",
                                "git_sha": "c0ffee1"}))
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(work)  # results/ssd/read_4k.json is read from the working directory
        source_ws = open_workspace(ExperimentConfig(**SOURCE))
        quiet = lambda text: None  # noqa: E731
        E.write(E.build(source_ws.config, repo=work, progress=quiet), SOURCE["name"])
        G.write(G.build(source_ws.config, progress=quiet), SOURCE["name"])
        cfg = ExperimentConfig(**SSD)
        write_nodes(source_ws.graph, demo_data / cfg.name, source=SOURCE["name"])
        path = work / f"{cfg.name}.yaml"
        path.write_text(yaml.safe_dump(SSD))
        yield {"cwd": work, "cfg": cfg, "config": path, "source": source_ws}


def test_ssd_caches_are_the_sources_plus_the_node_file(ssd_setup, demo_data):
    cfg = ssd_setup["cfg"]
    files = required_caches(cfg)
    assert files["traces_test"].parent == files["models"].parent == demo_data / "demo_vamana"
    assert files["nodes"] == demo_data / cfg.name / FILE
    missing = dataclasses.replace(cfg, name="demo_vamana_ssd_none")
    with pytest.raises(FileNotFoundError, match="budget_beam.ssd_nodes"):
        E.open_read_only(missing)
    src = source_config(cfg)
    assert resolved(src) == resolved(ssd_setup["source"].config)


def test_ssd_probe_times_the_ssd_search_and_checks_every_stop(ssd_setup, monkeypatch):
    monkeypatch.chdir(ssd_setup["cwd"])
    ws, _ = E.open_read_only(ssd_setup["cfg"])
    session = timed_session(ws, ws.config.k, ws.config.grid[-1])
    assert isinstance(session, _core.SsdTimedSearch) and on_ssd(session)
    ram = timed_session(ssd_setup["source"], ws.config.k, ws.config.grid[-1])
    assert isinstance(ram, _core.TimedSearch) and not on_ssd(ram)
    rp = E.replay_targets(ws.config, progress=lambda text: None)
    i, key = 0, f"{ws.config.curve_targets[2]}"
    plans, stops = E.plans_at(rp.table, float(key), rp.runs[key], i)
    vector = ws.bundle.test[[int(rp.rows[i])]]
    got = probe(session, ws.config.grid, vector, plans, stops, rp.traces.work[i], runs=3)
    assert got["path"] is None and got["path_reason"] == NO_SSD_PATH
    for m, run in got["methods"].items():
        assert run["stage_us"] is None and run["total_us"] > 0 and run["runs"] == 3
        assert run["final_list"] == stops[m]["stop"]
    m = "budget_beam"
    wrong = {**stops, m: {**stops[m], "dist": stops[m]["dist"] + 1}}
    with pytest.raises(ProbeMismatch):
        probe(session, ws.config.grid, vector, {m: plans[m]}, wrong, rp.traces.work[i], 1)


def test_ssd_export_and_groups_equal_the_source_in_every_counted_field(ssd_setup, demo_data,
                                                                       monkeypatch):
    monkeypatch.chdir(ssd_setup["cwd"])
    quiet = lambda text: None  # noqa: E731
    doc = E.build(ssd_setup["cfg"], repo=ssd_setup["cwd"], progress=quiet)
    meta = doc["meta"]
    assert meta["source_check"]["status"] == "equal" and meta["rules_from"] == "demo_vamana"
    assert meta["note"] == SSD_NOTE and meta["storage"]["cache_probe"]["cache_bypassed"]
    assert meta["sections"]["authors"]["status"] == NOT_RUN_FOR_GRAPH
    assert "stage_us is null" in meta["probe"]["note"]
    assert doc["disk_check"]["status"] == NOT_RUN_FOR_GRAPH  # no records in this folder
    for q in doc["queries"]:
        assert q["probe"]["path"] is None
        for runs in q["probe"]["targets"].values():
            assert all(r["stage_us"] is None for r in runs.values())
    for t in doc["targets"].values():
        assert t["recorded"]["authors"]["status"] == NOT_RUN_FOR_GRAPH
        assert t["recorded"]["storage_note"] == SSD_NOTE
    source = json.loads((demo_data / "demo" / "demo_vamana.json").read_text())
    changed = json.loads(json.dumps(doc))
    first = next(iter(changed["targets"]))
    changed["targets"][first]["price"] = -1.0
    with pytest.raises(CountedMismatch, match="price"):
        check_export(changed, source)
    E.write(doc, ssd_setup["cfg"].name)
    groups = G.build(ssd_setup["cfg"], progress=quiet)
    assert groups["meta"]["checks"]["source"]["status"] == "equal"
    assert groups["meta"]["note"] == SSD_NOTE
    theirs = json.loads((demo_data / "demo" / "groups" / "demo_vamana.json").read_text())
    groups["need_dist"][0] += 1
    with pytest.raises(CountedMismatch, match="need_dist"):
        check_groups(groups, theirs)
    q = source["queries"][0]
    check_replay(q, q)
    with pytest.raises(CountedMismatch, match="decisions"):
        check_replay({**q, "decisions": {}}, q)


def test_live_ssd_times_on_the_ssd_and_shows_the_cache_probe(ssd_setup, monkeypatch):
    monkeypatch.chdir(ssd_setup["cwd"])
    live = Live(ssd_setup["cfg"].name, ssd_setup["config"], progress=lambda text: None)
    assert on_ssd(live.session)
    caps = live.capabilities()
    assert caps["storage"]["note"] == SSD_NOTE
    assert caps["storage"]["cache_probe"]["cache_bypassed"] is True
    assert live.experiment_info()["storage"]["kind"] == "ssd"
    target = f"{ssd_setup['cfg'].curve_targets[2]}"
    got = live.query(target, int(live.half_b[0]), runs=100)
    assert got["storage_note"] == SSD_NOTE and "SsdTimedSearch.run_pass" in got["timing_note"]
    assert got["probe"]["path"] is None and got["probe"]["storage_note"] == SSD_NOTE
    timed = [m for m in got["methods"].values() if m["status"] == "run"]
    assert timed and all(m["time"]["runs"] == 100 for m in timed)


def test_recorded_rows_of_the_ssd_experiment_read_its_own_records():
    t = 0.95
    doc = recorded(REPO, SSD_EXP, t, "msmarco1m_vamana")
    rows = {r["method"]: r for r in doc["rows"]}
    record = json.loads((REPO / f"results/{SSD_EXP}/pareto/{t}_budget_beam.json").read_text())
    assert rows["budget_beam"]["time"]["ratio"] == record["time_speedup"]
    chosen = rows["one_shot_chosen"]
    assert chosen["sources"][0]["path"] == f"results/msmarco1m_vamana/tuned/caps/choice_{t}" \
                                           "_one_shot.json"
    assert chosen["timed_row"] == "one_shot_cap48" and chosen["chosen_cap"] == 48
    assert rows["one_shot_best"]["status"].startswith(NOT_RUN_FOR_GRAPH)
    assert doc["authors"]["status"] == NOT_RUN_FOR_GRAPH and doc["storage_note"] == SSD_NOTE
    assert set(doc["sections"]) >= {"authors", "tuned_pareto", "k", "holdout", "loaded"}


def test_disk_check_block_copies_its_records():
    block = disk_check_block(REPO, SSD_EXP)
    files = sorted((REPO / "results" / SSD_EXP / "disk_check").glob("*_*.json"))
    assert block["status"] == "available" and len(block["rows"]) == len(files) == 48
    for row in block["rows"]:
        record = json.loads((REPO / row["source"]["path"]).read_text())
        assert row["ratio"] == record["ratio"] and row["measured_ms"] == record["measured_ms"]
    s = block["summary"]
    timed = [r["ratio"] for r in block["rows"] if r["target_in_range"] and r["ratio"]]
    assert (s["measured_over_modelled"]["min"], s["measured_over_modelled"]["max"]) == \
        (min(timed), max(timed))
    assert 1.10 < s["measured_over_modelled"]["min"] < s["measured_over_modelled"]["max"] < 1.15
    assert np.isclose(s["t_read_ms_nov15"], 0.0652, atol=1e-4)
    assert s["speedup_difference_max_abs"] == max(abs(p["difference"])
                                                   for p in s["speedup_pairs"])
