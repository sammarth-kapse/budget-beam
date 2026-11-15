"""G3 tier 1: uncached SSD reads and the disk latency model."""
import json

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.evaluate import Curve, Resamples
from budget_beam.experiments.disk import (add_disk_costs, disk_at_target, run_disk,
                                          sectors_per_node)
from budget_beam.ssd import RECORD, load_read_latency, measure_read_latency
from conftest import UNIT_BRACKET


def test_sectors_per_node():
    assert sectors_per_node(384, 64) == 1   # MS MARCO, Vamana R = 64: 1,796 bytes
    assert sectors_per_node(960, 64) == 2   # GIST1M: 4,100 bytes
    assert sectors_per_node(1015, 8) == 1   # exactly 4,096 bytes
    assert sectors_per_node(1015, 9) == 2


def test_timed_reads_return_the_blocks_asked_for(tmp_path):
    path = tmp_path / "blocks.bin"
    blocks = np.zeros((64, 4096), np.uint8)
    blocks[:, 0] = np.arange(64)          # first byte names the block
    path.write_bytes(blocks.tobytes())
    order = [5, 63, 0, 17]
    seconds, checksum = _core.timed_reads(str(path), [b * 4096 for b in order], 4096)
    assert checksum == sum(order) and len(seconds) == 4 and np.all(seconds > 0)
    with pytest.raises(ValueError, match="unaligned"):
        _core.timed_reads(str(path), [100], 4096)
    with pytest.raises(ValueError, match="past the end"):
        _core.timed_reads(str(path), [64 * 4096], 4096)


def test_measure_read_latency_on_a_small_file(tmp_path):
    out = measure_read_latency(tmp_path, size_bytes=8 << 20, n_reads=300, warmup=20,
                               n_repeat=50)
    assert out["n_reads"] == 300 and out["file_bytes"] == 8 << 20
    assert 0 < out["t_read_ms_p50"] <= out["t_read_ms_p99"] and out["t_read_ms_mean"] > 0
    assert isinstance(out["cache_bypassed"], bool)
    assert not (tmp_path / "ssd_probe.bin").exists()   # the probe file is removed


def test_read_record_must_exist_and_bypass_the_cache(tmp_path):
    with pytest.raises(FileNotFoundError, match="budget_beam.ssd"):
        load_read_latency(tmp_path / "missing.json")
    path = tmp_path / "read.json"
    path.write_text(json.dumps({"t_read_ms_mean": 0.001, "cache_bypassed": False}))
    with pytest.raises(ValueError, match="page cache"):
        load_read_latency(path)


def _curve(rng, scale):
    recall = np.clip(np.linspace(0.90, 0.99, 6)[:, None] + rng.normal(0, 0.02, (6, 300)), 0, 1)
    nexp = np.linspace(20, 120, 6)[:, None] * rng.uniform(0.5, 1.5, (6, 300)) * scale
    seconds = nexp * 4e-6 + 1e-5
    passes = seconds[:, None, :] * rng.uniform(1.0, 1.1, (6, 3, 300))
    return Curve(recall, {"nexp": nexp}, pass_seconds=passes)


def test_disk_model_runs_between_cpu_and_read_limits():
    """Free reads give the time speedup; free CPU gives the read speedup."""
    rng = np.random.default_rng(0)
    fixed, ours = _curve(rng, 1.0), _curve(rng, 0.5)
    rs = Resamples(300, 3, n_boot=50)
    free_reads = disk_at_target(add_disk_costs(ours, 1, 0.0),
                                add_disk_costs(fixed, 1, 0.0), 0.95, rs)
    assert np.isclose(free_reads["disk_speedup_vs_fixed"][0],
                      free_reads["time_speedup_vs_fixed"][0])
    no_cpu = [Curve(c.recall, c.counts, pass_seconds=np.full_like(c.pass_seconds, 1e-12))
              for c in (fixed, ours)]
    free_cpu = disk_at_target(add_disk_costs(no_cpu[1], 2, 1e-4),
                              add_disk_costs(no_cpu[0], 2, 1e-4), 0.95, rs)
    assert np.isclose(free_cpu["disk_speedup_vs_fixed"][0],
                      free_cpu["reads_speedup_vs_fixed"][0])
    assert len(free_cpu["disk_speedup_per_pass"]) == 3


def test_disk_step_runs_and_matches_replay(any_workspace, unit_targets, tmp_path,
                                           monkeypatch):
    monkeypatch.chdir(tmp_path)
    unit_targets(any_workspace)
    RECORD.parent.mkdir(parents=True)
    RECORD.write_text(json.dumps({"t_read_ms_mean": 0.08, "cache_bypassed": True}))
    records = run_disk(any_workspace, bracket_max=UNIT_BRACKET)
    policies = any_workspace.config.policies
    disk = [r for r in records if r["kind"] == "disk"]
    assert all(r["live_matches_replay"] for r in disk if r["policy"] in policies)
    assert all(r["bracket_ok"] or not r["target_in_range"] or r["bracket_knob_limit"]
               for r in disk)
    assert {r["policy"] for r in disk} == set(policies) | {"oracle", "oracle_expansions"}
    for r in disk:
        assert r["sectors_per_node"] == 1 and r["t_read_ms"] == 0.08
        if r["policy"] == "fixed" and r["disk_speedup_vs_fixed"] is not None:
            assert np.isclose(r["disk_speedup_vs_fixed"][0], 1.0)
        if r.get("disk_ms_at_target") is not None and np.isfinite(r["disk_ms_at_target"]):
            assert r["disk_ms_at_target"] > r["cpu_ms_at_target"]
    assert (any_workspace.config.results_dir / "disk" / "disk_curves.csv").exists()
