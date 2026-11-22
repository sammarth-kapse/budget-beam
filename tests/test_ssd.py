"""Task K1-a: the SSD search (every expansion reads its node's record, uncached)."""
import dataclasses
import json
import sys

import numpy as np
import pytest

from budget_beam import _core, cli, records
from budget_beam.config import data_dir
from budget_beam.experiments import disk_check, storage, tuned_caps_timed
from budget_beam.experiments.disk import run_disk, sectors_per_node
from budget_beam.experiments.pareto import run_pareto
from budget_beam.experiments.setup import open_workspace
from budget_beam.ssd import BLOCK, CACHED_READ_S
from budget_beam.ssd_nodes import (FILE, NodeFile, SsdGraph, check_records, device_bytes_read,
                                   layout, write_nodes)
from budget_beam.timing import EachRun, KernelRun, instrumented_pass, time_runs
from conftest import UNIT_BRACKET

POLICIES = ["fixed", "one_shot", "one_shot_staged", "recall_target", "patience",
            "budget_beam"]
SINGLE_LAYER = {"vamana": "vamana_workspace", "nsg": "nsg_workspace"}
_NODE_FILES = {}


def _clean(sha):
    return lambda: {"git_sha": sha, "git_dirty": False, "git_dirty_paths": []}


def _node_file(ws) -> NodeFile:
    """The workspace graph's node file, written once per session beside its data."""
    folder = data_dir() / f"{ws.config.name}_nodes"
    if ws.config.name not in _NODE_FILES:
        if not (folder / FILE).exists():
            write_nodes(ws.graph, folder)
        _NODE_FILES[ws.config.name] = NodeFile.open(folder, ws.graph)
    return _NODE_FILES[ws.config.name]


@pytest.fixture(params=list(SINGLE_LAYER))
def single_layer(request):
    """A single-layer workspace (the SSD search's graphs) and its node file."""
    ws = request.getfixturevalue(SINGLE_LAYER[request.param])
    return ws, _node_file(ws)


def _knobs(spec):
    knobs = spec.knobs()
    return [knobs[i] for i in sorted({0, len(knobs) // 2, len(knobs) - 1})]


def test_layout_is_the_disk_models():
    for dim, degree in ((384, 64), (960, 32), (32, 64), (1000, 100)):
        assert layout(dim, degree)["sectors_per_node"] == sectors_per_node(dim, degree)
    assert layout(384, 64)["stride"] == layout(960, 32)["stride"] == BLOCK  # 1796, 3972 bytes
    assert layout(960, 64)["stride"] == 2 * BLOCK  # 4100 bytes


def test_node_file_is_written_once_and_checked_record_by_record(vamana_workspace, tmp_path):
    graph = vamana_workspace.graph
    meta = write_nodes(graph, tmp_path)
    lay = layout(graph.vectors.shape[1], graph.adj.shape[1])
    path = tmp_path / FILE
    assert path.stat().st_size == len(graph.adj) * lay["stride"] == meta["file_bytes"]
    assert meta["record_check"]["ok"] and meta["spot_check"]["ok"]
    assert meta["cache_probe"]["cache_bypassed"]
    with pytest.raises(FileExistsError, match="written once"):
        write_nodes(graph, tmp_path)
    # a changed byte in one neighbour id is found, and named
    node = 17
    data = bytearray(path.read_bytes())
    data[node * lay["stride"] + 4 * lay["dim"] + 4] ^= 1
    path.write_bytes(bytes(data))
    check = check_records(graph, path)
    assert not check["ok"] and check["bad_nodes"] == [node]


def test_node_file_must_match_its_graph(vamana_workspace, nsg_workspace, tmp_path):
    write_nodes(vamana_workspace.graph, tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        NodeFile.open(tmp_path, nsg_workspace.graph)
    with pytest.raises(FileNotFoundError, match="ssd_nodes"):
        NodeFile.open(tmp_path / "none", vamana_workspace.graph)


@pytest.mark.parametrize("name", POLICIES)
def test_ssd_search_equals_the_in_ram_search(single_layer, name):
    """Ids, distances, stop stage, final list and work, for several knobs."""
    ws, nodes = single_layer
    on_ssd = SsdGraph.wrap(ws.graph, nodes)
    spec = ws.specs()[name]
    picked = ws.half_b[:40]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    runs = {knob: KernelRun(spec.schedule(knob), spec.build(knob)) for knob in _knobs(spec)}
    ram = time_runs(ws.graph, queries, kth, runs, ws.config.k, reps=1, warmup=2)
    ssd = time_runs(on_ssd, queries, kth, runs, ws.config.k, reps=1, warmup=2)
    for knob in runs:
        for key in ("ids", "dists", "stop_stage", "final_list", "ndist", "nexp", "n_checks"):
            assert np.array_equal(ssd[knob][key], ram[knob][key]), (name, knob, key)


@pytest.mark.parametrize("name", POLICIES)
def test_ssd_instrumented_pass_takes_the_ssd_timed_path(single_layer, name):
    ws, nodes = single_layer
    on_ssd = SsdGraph.wrap(ws.graph, nodes)
    spec = ws.specs()[name]
    knob = spec.knobs()[len(spec.knobs()) // 2]
    picked = ws.half_b[:60]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    run = KernelRun(spec.schedule(knob), spec.build(knob))
    timed = time_runs(on_ssd, queries, kth, {name: run}, ws.config.k, reps=1, warmup=2)[name]
    probe = instrumented_pass(on_ssd, queries, run, ws.config.k, warmup=2)
    in_ram = instrumented_pass(ws.graph, queries, run, ws.config.k, warmup=2)
    for key in ("final_list", "ndist", "nexp", "n_checks"):
        assert np.array_equal(probe[key], timed[key]), key
    assert np.array_equal(probe["model_calls"], in_ram["model_calls"])


def _fixed_run(ws):
    spec = ws.specs()["fixed"]
    knob = spec.knobs()[len(spec.knobs()) // 2]
    return KernelRun(spec.schedule(knob), None)


@pytest.mark.skipif(device_bytes_read() is None, reason="needs macOS proc_pid_rusage")
def test_reads_per_query_are_expansions_times_sectors(vamana_workspace):
    """Counted by the OS, not in the loop: the bytes the device delivered during a
    pass equal (expansions x sectors per node) reads of one record each."""
    ws = vamana_workspace
    nodes = _node_file(ws)
    stride, sectors = nodes.meta["stride"], nodes.meta["sectors_per_node"]
    rng = np.random.default_rng(3)
    offsets = (rng.choice(len(ws.graph.adj), 400, replace=False) * stride).tolist()
    before = device_bytes_read()
    _core.timed_reads(str(nodes.path), offsets, stride)
    per_read = (device_bytes_read() - before) / len(offsets)  # 16 KB pages on Apple SSDs
    assert per_read >= stride
    run = _fixed_run(ws)
    session = _core.SsdTimedSearch(ws.graph.core, str(nodes.path), ws.config.k,
                                   max(run.schedule), nodes.block)
    queries = np.ascontiguousarray(ws.bundle.test[ws.half_b[:60]], np.float32)
    before = device_bytes_read()
    out = session.run_pass(queries, run.schedule, None)
    delivered = device_bytes_read() - before
    # one read of `sectors` blocks per expansion: reads = expansions x sectors blocks
    preads = int(out["work"][:, 1].sum())
    assert session.sectors_per_node == sectors and session.record_stride == stride
    assert abs(delivered - preads * per_read) <= 0.005 * preads * per_read + 65536


def test_ssd_reads_are_not_served_from_the_cache(vamana_workspace):
    """Each query's extra time per expansion stays well above a cached read, also on
    a second pass over the same queries (as ssd.py checks its probe file)."""
    ws = vamana_workspace
    nodes = _node_file(ws)
    on_ssd = SsdGraph.wrap(ws.graph, nodes)
    picked = ws.half_b[:50]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    run = {"fixed": _fixed_run(ws)}
    ram = time_runs(ws.graph, queries, kth, run, ws.config.k, reps=2, warmup=2)["fixed"]
    ssd = time_runs(on_ssd, queries, kth, run, ws.config.k, reps=2, warmup=2)["fixed"]
    for p in range(2):
        extra = (ssd["pass_seconds"][p] - ram["seconds"]) / ssd["nexp"]
        assert np.median(extra) > CACHED_READ_S, (p, np.median(extra))


def test_ssd_search_refuses_what_it_cannot_read(workspace, vamana_workspace, tmp_path):
    with pytest.raises(ValueError, match="single-layer"):
        write_nodes(workspace.graph, tmp_path / "hnsw")  # HNSW: upper layers
    nodes = _node_file(vamana_workspace)
    short = tmp_path / "short.bin"  # one record short (never read from the real file,
    short.write_bytes(bytes(nodes.meta["file_bytes"] - nodes.meta["stride"]))  # cache)
    with pytest.raises(ValueError, match="bytes"):
        _core.SsdTimedSearch(vamana_workspace.graph.core, str(short), 10, 64, BLOCK)
    on_ssd = SsdGraph.wrap(vamana_workspace.graph, nodes)
    q = vamana_workspace.bundle.test[:4]
    with pytest.raises(ValueError, match="no SSD path"):
        time_runs(on_ssd, q, vamana_workspace.bundle.kth_test[:4],
                  {"each": EachRun([[32]] * 4)}, 10, reps=1, warmup=1)


def _read_record(root):
    path = root / "results" / "ssd" / "read_4k.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"t_read_ms_mean": 0.065, "t_read_ms_p50": 0.065,
                                "cache_bypassed": True, "date": "2026-11-15",
                                "git_sha": "c0ffee1"}))


@pytest.fixture
def ssd_ws(vamana_workspace, tmp_path, monkeypatch):
    """unit_vamana with storage: ssd, beside it (graph_from), and its node file."""
    monkeypatch.chdir(tmp_path)
    _read_record(tmp_path)
    cfg = dataclasses.replace(vamana_workspace.config, name="unit_vamana_ssd",
                              graph_from="unit_vamana", storage="ssd")
    folder = data_dir() / cfg.name
    if not (folder / FILE).exists():
        write_nodes(vamana_workspace.graph, folder, source="unit_vamana")
    return open_workspace(cfg)


def _listing(folder):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def test_ssd_workspace_reuses_the_source_read_only(vamana_workspace, tmp_path, monkeypatch):
    source = data_dir() / "unit_vamana"
    before = _listing(source)
    monkeypatch.chdir(tmp_path)
    _read_record(tmp_path)
    cfg = dataclasses.replace(vamana_workspace.config, name="unit_vamana_ssd",
                              graph_from="unit_vamana", storage="ssd")
    if not (data_dir() / cfg.name / FILE).exists():
        write_nodes(vamana_workspace.graph, data_dir() / cfg.name, source="unit_vamana")
    ws = open_workspace(cfg)
    assert _listing(source) == before  # nothing built or written there
    assert isinstance(ws.graph, SsdGraph)
    for split in ("train", "test"):
        a, b = getattr(ws, split), getattr(vamana_workspace, split)
        assert np.array_equal(a.feats, b.feats) and np.array_equal(a.work, b.work)
    assert np.array_equal(ws.models.work_mult, vamana_workspace.models.work_mult)
    st = ws.storage
    assert st["kind"] == "ssd" and st["block"] == BLOCK and st["t_read_ms"] == 0.065
    assert st["file"].endswith(f"unit_vamana_ssd/{FILE}") and st["trace_check"]["equal"]
    assert st["cache_probe"]["cache_bypassed"] and "not a DiskANN" in st["not_real"]
    path = ws.record(tmp_path / "out", "r", x=1)
    record = json.loads(path.read_text())
    assert record["storage"]["file"] == st["file"] and record["config"]["storage"] == "ssd"
    assert "storage" not in records.resolved(vamana_workspace.config)


def test_trace_check_finds_a_changed_trace(ssd_ws, vamana_workspace):
    traces = {"train": dataclasses.replace(vamana_workspace.train),
              "test": vamana_workspace.test}
    traces["train"].work = traces["train"].work.copy()
    traces["train"].work[3, 2, 0] += 1
    check = storage.check_traces(vamana_workspace.graph, vamana_workspace.bundle, traces,
                                 ssd_ws.config)
    assert not check["equal"] and not check["train"]["work"] and check["train"]["feats"]


def test_ssd_config_needs_graph_from_and_runs_only_ssd_steps(vamana_workspace, ssd_ws,
                                                            monkeypatch):
    with pytest.raises(ValueError, match="graph_from"):
        dataclasses.replace(vamana_workspace.config, name="x", storage="ssd")
    with pytest.raises(ValueError, match="storage"):
        dataclasses.replace(vamana_workspace.config, name="x", storage="tape")
    monkeypatch.setattr(cli, "load_config", lambda path: ssd_ws.config)
    monkeypatch.setattr(cli, "open_workspace", lambda cfg: pytest.fail("opened"))
    for steps in (["offline"], ["pareto", "disk"], ["loaded"], ["tuned_caps"]):
        monkeypatch.setattr(sys, "argv", ["cli", "x.yaml", "--steps", *steps])
        with pytest.raises(SystemExit):
            cli.main()
    assert storage.refused_steps(["pareto", "tuned_caps_timed", "disk_check", "timed"]) == []


def test_plan_only_times_and_writes_nothing(vamana_workspace, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_config", lambda path: vamana_workspace.config)
    monkeypatch.setattr(cli, "open_workspace", lambda cfg: vamana_workspace)
    monkeypatch.setitem(cli.STEPS, "pareto", lambda ws: pytest.fail("timed"))
    monkeypatch.setattr(sys, "argv", ["cli", "x.yaml", "--steps", "pareto", "--plan-only"])
    cli.main()
    assert "estimated" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()
    monkeypatch.setattr(sys, "argv", ["cli", "x.yaml", "--steps", "offline", "--plan-only"])
    with pytest.raises(SystemExit):
        cli.main()


def test_tuned_caps_timed_reads_the_source_choices(ssd_ws, vamana_workspace, monkeypatch):
    folder = tuned_caps_timed.choices_folder(ssd_ws.config)
    assert str(folder) == "results/unit_vamana/tuned/caps"
    source = records.resolved(vamana_workspace.config)
    cfg = ssd_ws.config
    assert tuned_caps_timed.same_choice_config(source, cfg)
    assert tuned_caps_timed.same_choice_config({**source, "curve_targets": [0.95]}, cfg)
    assert not tuned_caps_timed.same_choice_config({**source, "k": 1}, cfg)
    assert not tuned_caps_timed.same_choice_config({**source, "name": "other"}, cfg)
    monkeypatch.setattr(tuned_caps_timed, "uncommitted", lambda folders: [])
    for t in cfg.curve_targets:
        path = folder / f"choice_{t}_one_shot.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"config": source, "git_dirty": False, "git_sha": "abc",
                                    "chosen_cap": 48, "caps": [tuned_caps_timed.cap_name(c)
                                                               for c in
                                                               tuned_caps_timed.CAPS]}))
    choices = tuned_caps_timed.read_choices(ssd_ws)
    assert {c["chosen_cap"] for c in choices.values()} == {48}
    assert all(c["record"].startswith("results/unit_vamana/") for c in choices.values())


def test_disk_check_compares_measured_with_modelled(ssd_ws, vamana_workspace, unit_targets,
                                                    monkeypatch):
    """The SSD pareto against the source's modelled disk records at the same knobs."""
    monkeypatch.setattr(records, "code_state", _clean("abc1234"))
    monkeypatch.setattr(disk_check, "uncommitted", lambda folders: [])
    for ws in (vamana_workspace, ssd_ws):
        unit_targets(ws)
        monkeypatch.setattr(ws.config, "policies", ("fixed", "budget_beam"))
        monkeypatch.setitem(ws.config.timing, "max_queries", 40)
    run_pareto(vamana_workspace, UNIT_BRACKET)
    run_disk(vamana_workspace, UNIT_BRACKET)  # reuses pareto's timings: same commit
    with pytest.raises(disk_check.DiskCheckRefused, match="run pareto first"):
        disk_check.run_disk_check(ssd_ws)
    run_pareto(ssd_ws, UNIT_BRACKET)
    pareto = json.loads((ssd_ws.config.results_dir / "pareto" /
                         f"{ssd_ws.config.curve_targets[0]}_fixed.json").read_text())
    assert pareto["storage"]["kind"] == "ssd"
    out = disk_check.run_disk_check(ssd_ws)
    assert {r["policy"] for r in out} >= {"fixed", "budget_beam", "oracle"}
    for r in out:
        assert (ssd_ws.config.results_dir / "disk_check" /
                f"{r['target']}_{r['policy']}.json").exists()
        if r["timed"]:
            assert r["same_ladder"] and r["ratio"] > 0 and r["measured_ms"] > r["modelled_cpu_ms"]
            assert r["reads_ratio"] == pytest.approx(1.0)
            assert all(p["ratio"] is not None for p in r["points"])
        else:
            assert r["measured_ms"] is None and r["ratio"] is None
