"""The `baselines` step (tasks B1, B2): the authors' DARTH and LAET from their code.

Everything but the last test runs without the authors' build. The last runs
the whole step on a small synthetic bundle when a build exists
(BUDGET_BEAM_EXTERNAL or $BUDGET_BEAM_DATA/external, scripts/build_baselines.sh).
"""
import json
import math

import numpy as np
import pytest

from budget_beam.cli import format_table
from budget_beam.data import Bundle
from budget_beam.data.export import export_bundle
from budget_beam.data.vecs import read_vecs, write_vecs
from budget_beam.evaluate import Resamples, cost_at
from budget_beam.experiments.baselines import _official_runs, run_baselines
from budget_beam.experiments.setup import ExperimentConfig, open_bundle_workspace
from budget_beam.official import authors, external, matched, report
from budget_beam.official.ladder import plan_ladder

DARTH_LOG = """>> Loading base vectors from: x
INDEX seconds=0.11
GENERATE split=training queries=2000 rows=378413 features=11 seconds=1.19
INTERVALS target=0.9 queries_reaching_target=2000 average_dists=112.35 ipi=56 mpi=11
INTERVALS target=0.95 queries_reaching_target=1999 average_dists=145.38 ipi=73 mpi=15
TRAIN model=regression seconds=0.70
METRICS split=training model=regression rows=378413 mse=0.0010 mae=0.0079 r2=0.94
SEARCH target=0.9 queries=500 recall=0.923 rqut=0.18 queries_below_target=90 seconds=0.003
SEARCH target=0.95 queries=500 recall=0.9672 rqut=0.266 queries_below_target=133 seconds=0.003
Target 0.99: No training query reaches target recall; increase efSearch/nprobe or lower target recall
"""
LAET_LOG = """LAET_TRAINING threshold=100 rows=2000 queries=2000
TARGET recall=0.9
TUNE multiplier=2.54999995232 recall=1 rqut=0
TUNE multiplier=0.899999976158 recall=0.9138 rqut=0.22
SELECTED multiplier=0.899999976158 recall=0.9138 rqut=0.22
SEARCH target=0.9 recall=0.9264 rqut=0.172 seconds=0.0082
TARGET recall=0.95
TUNE multiplier=1.04999995232 recall=0.952 rqut=0.364
SELECTED multiplier=1.04999995232 recall=0.952 rqut=0.364
SEARCH target=0.95 recall=0.9594 rqut=0.312 seconds=0.0087
TARGET recall=0.99
Target 0.99: no multiplier reached the validation criterion
"""


def _run(text):
    lines, failures = authors.parse_output(text)
    return authors.PipelineRun(lines, failures, 1, True, None, [])


def test_parse_output_reads_tagged_lines_and_refusals():
    run = _run(DARTH_LOG)
    assert [f["ipi"] for f in run.tagged("INTERVALS")] == ["56", "73"]
    assert run.tagged("SEARCH")[1]["recall"] == "0.9672"
    assert set(run.failures) == {0.99} and "No training query" in run.failures[0.99]
    assert not any(tag.startswith(">>") for tag, _ in run.lines)


def test_official_runs_keep_refused_targets(tmp_path):
    runs, info = _official_runs({"darth": _run(DARTH_LOG), "laet": _run(LAET_LOG)},
                                (0.9, 0.95, 0.99), tmp_path)
    lines = {r.name: r.line() for r in runs}
    assert lines["darth_0.95"] == (f"darth_0.95 darth 500 0.95 73 15 "
                                   f"{tmp_path / 'darth' / 'darth.regression.txt'}")
    # The multiplier goes to the driver exactly as the pipeline printed it.
    assert lines["laet_0.9"].split()[3:5] == ["100", "0.899999976158"]
    assert info[("laet", 0.9)]["tuning"]["tune"][0] == [2.54999995232, 1.0]
    for method in ("darth", "laet"):  # refused: kept, with the message, and no run
        entry = info[(method, 0.99)]
        assert "run" not in entry and entry["refused"]
    assert len(runs) == 4


def test_pipeline_args_and_cache_key(tmp_path):
    counts = {"train": 20000, "half_a": 2500, "half_b": 2500}
    args = authors.pipeline_args("darth", tmp_path, tmp_path / "i.index", tmp_path / "o",
                                 (0.9, 0.95), counts, 10, threads=8)
    pairs = dict(zip(args[::2], args[1::2]))
    assert pairs["--method"] == "darth" and pairs["--M"] == "16"
    assert pairs["--efConstruction"] == "200" and pairs["--efSearch"] == "500"
    assert pairs["--training-query-num"] == "20000" and pairs["--query-num"] == "2500"
    assert pairs["--target-recalls"] == "0.9,0.95" and args[-1] == "--evaluate"
    other = authors.pipeline_args("darth", tmp_path, tmp_path / "i.index", tmp_path / "o",
                                  (0.9, 0.95), counts, 10, threads=2)
    assert authors._key(args) == authors._key(other)  # thread counts change no result
    laet = dict(zip(*[iter(authors.pipeline_args("laet", tmp_path, tmp_path / "i", tmp_path,
                                                 (0.9,), counts, 10, 1))] * 2))
    assert "--method" not in laet and laet["--fixed-amount-of-search"] == "100"


def _recall_curve(ef):
    """Rising recall with a small wiggle, so it is not monotone everywhere."""
    return 1 - 0.3 * math.exp(-ef / 60) - 0.004 * (ef % 7 == 3)


def test_plan_ladder_brackets_every_level():
    calls = []

    def recall_at(efs):
        calls.append(list(efs))
        return {ef: _recall_curve(ef) for ef in efs}

    coarse = [10, 14, 20, 28, 40, 56, 80, 113, 160, 226, 320, 452, 640, 905, 1024]
    levels = [0.70, 0.9, 0.95, 0.97, 0.99, 1.0]
    plan = plan_ladder(recall_at, levels, coarse, 10, 1024)
    seen = plan["recall"]
    for level, (lo, hi) in plan["brackets"].items():
        assert hi - lo == 1 and seen[lo] < level <= seen[hi]
        assert {lo, hi} <= set(plan["ladder"])
    assert plan["outside"] == {0.70: "below the smallest efSearch",
                               1.0: "above the largest efSearch"}
    assert 1024 in plan["ladder"]  # nothing is 1 point beyond 0.99: the end of the range
    assert all(seen[ef] == _recall_curve(ef) for ef in plan["ladder"])
    assert len(calls) <= 12  # one call per bisection round, not one per efSearch


def _plain(levels, costs, n=4000, passes=3, seed=0):
    """A plain curve whose points have exactly these mean recalls and costs."""
    rng = np.random.default_rng(seed)
    recall = np.stack([rng.permutation(np.r_[np.ones(int(round(l * n))),
                                             np.zeros(n - int(round(l * n)))])
                       for l in levels])
    ndist = np.tile(np.asarray(costs, float)[:, None], (1, n))
    seconds = np.asarray(costs, float)[:, None] * 1e-6 * n * np.ones((1, passes))
    return matched.ladder_curve(recall, ndist, seconds), recall


def test_matched_speedup_reads_plain_at_the_methods_recall():
    plain, recall = _plain([0.90, 0.92, 0.94, 0.96], [100, 140, 200, 300])
    n = recall.shape[1]
    own = np.r_[np.ones(3720), np.zeros(n - 3720)]  # mean recall 0.93
    method = matched.one_point(own, np.full(n, 120.0), np.full(3, 120e-6 * n))
    rs = Resamples(n, 3, n_boot=200)
    expected = cost_at(np.array([0.90, 0.92, 0.94, 0.96]), np.array([100, 140, 200, 300.]),
                       0.93) / 120
    dist = matched.matched_speedup(plain, method, "ndist", rs)
    assert dist[0] == pytest.approx(expected) and dist[1] <= dist[0] <= dist[2]
    time = matched.matched_speedup(plain, method, "seconds", rs)
    assert time[0] == pytest.approx(expected)
    assert matched.per_pass_speedup(plain, method) == pytest.approx([expected] * 3)
    far = matched.one_point(np.ones(n), np.full(n, 120.0), np.full(3, 1.0))
    assert matched.matched_speedup(plain, far, "ndist", rs) is None  # beyond the ladder
    b = matched.plain_bracket(recall, np.array([20, 21, 40, 41]), 0.93)
    assert b["efs"] == [21, 40] and not b["adjacent"]
    assert b["below"] == pytest.approx(0.01) and b["above"] == pytest.approx(0.01)


def test_export_halves_round_trip_and_reuse(workspace, tmp_path):
    bundle, a, b = workspace.bundle, workspace.half_a, workspace.half_b[:100]
    done = export_bundle(bundle, tmp_path, {"half_a": a, "half_b": b})
    paths = done["paths"]
    assert not done["reused"]
    assert np.array_equal(read_vecs(paths["half_a"]), bundle.test[a])
    assert np.array_equal(read_vecs(paths["gt_half_b"]), bundle.gt_test[b])
    assert np.array_equal(read_vecs(paths["base"]), bundle.base)
    assert export_bundle(bundle, tmp_path, {"half_a": a, "half_b": b})["reused"]
    with pytest.raises(ValueError, match="another export"):
        export_bundle(bundle, tmp_path, {"half_a": a, "half_b": workspace.half_b[:50]})


def test_layout_links_our_files_under_their_names(tmp_path):
    paths = {}
    for key in authors.LAYOUT:
        paths[key] = tmp_path / f"ours_{key}.fvecs"
        paths[key].write_text(key)
    for _ in range(2):  # a second layout over the first changes nothing
        authors.make_layout(tmp_path / "authors", paths)
    slot = tmp_path / "authors" / authors.SLOT
    for key, name in authors.LAYOUT.items():
        assert (slot / name).is_symlink() and (slot / name).read_text() == key


def test_recall_from_ids_is_tie_aware(tmp_path):
    rng = np.random.default_rng(3)
    base = rng.standard_normal((300, 8)).astype(np.float32)
    queries = rng.standard_normal((3, 8)).astype(np.float32)
    kth = np.argsort(((base - queries[0]) ** 2).sum(1))[3]
    base[299] = base[kth]  # a twin of query 0's 4th neighbour: an exact tie at rank k
    bundle = Bundle.from_vectors("tie", base, queries[:1], queries, k=4)
    write_vecs(tmp_path / "base.fvecs", base)
    ids = bundle.gt_test.copy()
    tie, theirs = report.recalls(ids, queries, tmp_path / "base.fvecs", bundle.kth_test,
                                 bundle.gt_test)
    assert np.all(tie == 1) and np.all(theirs == 1)
    row = list(ids[0])
    twin = 299 if kth in row else kth
    ids[0, row.index(kth if twin == 299 else 299)] = twin  # the twin the truth left out
    ids[1, -1] = -1  # a search that returned fewer than k
    tie, theirs = report.recalls(ids, queries, tmp_path / "base.fvecs", bundle.kth_test,
                                 bundle.gt_test)
    assert tie[0] == 1 and theirs[0] == 0.75  # the twin counts for us, not for them
    assert tie[1] == 0.75 and theirs[1] == 0.75


def test_load_build_refuses_other_code(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_baselines"):
        external.load_build(tmp_path)
    pins = external.read_pins()
    binary = tmp_path / "bin"
    binary.write_text("")
    manifest = {"darth": {"url": pins["DARTH_URL"], "commit": pins["DARTH_COMMIT"]},
                "lightgbm": {"url": pins["LIGHTGBM_URL"], "tag": pins["LIGHTGBM_TAG"],
                             "commit": pins["LIGHTGBM_COMMIT"]},
                "build_type": "Release", "cmake_config": [], "compiler": "c",
                "driver_sha256": external.driver_sha256(),
                "binaries": {"darth_pipeline": str(binary), "laet_pipeline": str(binary),
                             "driver": str(binary)}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert external.load_build(tmp_path).source()["darth"]["commit"] == pins["DARTH_COMMIT"]
    for change in ({"darth": {"url": "x", "commit": "0" * 40}}, {"driver_sha256": "0"}):
        (tmp_path / "manifest.json").write_text(json.dumps({**manifest, **change}))
        with pytest.raises(ValueError):
            external.load_build(tmp_path)


def test_tables_print_refused_and_out_of_range_rows():
    rows = [{"kind": "baselines", "method": "laet", "target": 0.99, "target_in_range": False,
             "refused": "no multiplier reached the validation criterion"},
            {"kind": "baselines", "method": "darth", "target": 0.95, "target_in_range": True,
             "plain_in_range": False, "plain_bracket": None, "knob": {"ipi": 3}}]
    table = format_table("baselines", rows)
    assert "out of range" in table and "plain out of range" in table
    assert "no multiplier reached" in table and "ipi=3" in table


def _have_build():
    try:
        external.load_build()
    except (FileNotFoundError, ValueError):
        return False
    return True


def test_baselines_step_end_to_end(data_root, tmp_path, monkeypatch):
    if not _have_build():
        pytest.skip("the authors' code is not built (scripts/build_baselines.sh)")
    config = ExperimentConfig(
        name="unit_baselines",
        dataset=dict(name="synth_unit_baselines", source="synthetic", n_base=4000,
                     n_train=800, n_test=400, dim=24),
        curve_targets=(0.9, 0.95, 0.99), timing=dict(reps=2, max_queries=150))
    monkeypatch.chdir(tmp_path)  # records go to results/ under the temporary folder
    records = run_baselines(open_bundle_workspace(config))
    official = [r for r in records if r["kind"] == "baselines" and r["target_in_range"]]
    assert official, "no official run"
    for r in official:
        assert r["ids_match_pipeline"] and r["counts_reproduce"]
        assert r["recall_mean"] >= r["recall_their_definition"]
        assert r["dist_mean"] > r["dist_layer0_mean"] > 0  # ours also counts the descent
    setup = records[-1]
    assert setup["plain_variants_identical"] and setup["ids_stable_across_passes"]
    assert {r["method"] for r in records if r["kind"] == "baselines"} == {"darth", "laet"}
    assert len([r for r in records if r["kind"] == "baselines"]) == 6  # nothing dropped
