"""Task F: the `holdout` step reads a holdout file once with frozen knobs and rivals."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from budget_beam import cli, records
from budget_beam.calibrate import calibrate
from budget_beam.config import data_dir
from budget_beam.data.holdout import NEAR_COS, Holdout, make_holdout
from budget_beam.evaluate import at_target
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_choice as C
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import holdout as HO
from budget_beam.experiments import holdout_inputs as HI
from budget_beam.experiments import tuned_best as TB
from budget_beam.experiments import tuned_caps, tuned_caps_best as B
from budget_beam.experiments import tuned_caps_timed
from budget_beam.experiments.holdout_inputs import HoldoutRefused
from budget_beam.experiments.offline import run_offline
from budget_beam.experiments.setup import load_config
from budget_beam.experiments.tuned_caps import counted_curve, run_tuned_caps
from budget_beam.traces import Traces, collect
from conftest import UNIT_TARGETS, estimates_outside

REPO = Path(__file__).resolve().parents[1]
ROWS = (C.BASE, "label_final")
CLEAN = {"git_sha": "abc1234", "git_dirty": False, "git_dirty_paths": []}


@pytest.fixture(scope="module")
def holdout_ws(workspace, tmp_path_factory):
    """The unit workspace (its bracketed target and 0.5, below every curve) with
    clean committed offline, tuned_caps, rival_choice and tuned_best records."""
    root = tmp_path_factory.mktemp("holdout")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(root)
        mp.setenv("BUDGET_BEAM_DATA", str(root / "data"))
        t = UNIT_TARGETS[workspace.graph.kind]
        mp.setattr(workspace.config, "targets", t)
        mp.setattr(workspace.config, "curve_targets", tuple(t) + (0.5,))
        mp.setattr(records, "code_state", lambda: CLEAN)
        for module in (tuned_caps_timed, AF, TB, B):
            mp.setattr(module, "uncommitted", lambda folders: [])
        mp.setattr(C, "candidates_of", lambda: list(ROWS))
        run_offline(workspace)
        run_tuned_caps(workspace)
        AB.run_ablate(workspace, ("v1", "one_shot", "label_final", C.CHOICE))
        TB.run_tuned_best(workspace)
        yield workspace


def _queries(ws, seed: int, train_rows=None) -> np.ndarray:
    """Perturbed test queries and, nearer train than 0.98, perturbed train queries."""
    rng = np.random.default_rng(seed)
    test = ws.bundle.test[:300] + 0.02 * rng.standard_normal((300, ws.bundle.test.shape[1]))
    train = ws.bundle.train[:100] + 0.005 * rng.standard_normal((100, ws.bundle.train.shape[1]))
    q = np.vstack([test, train])
    q = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    if train_rows is not None:
        q[: len(train_rows)] = ws.bundle.train[train_rows]
    return q


def _write(ws, name: str, seed: int = 1, **kw) -> Holdout:
    h = make_holdout(name, ws.bundle, _queries(ws, seed, **kw), {"source": "synthetic test"})
    h.save(data_dir())
    return h


def _folder(ws, name: str) -> Path:
    return ws.config.results_dir / HI.STEP / name


def _digests(ws) -> dict:
    """Every file the step must never write: the experiment's other records and caches."""
    roots = [ws.config.results_dir, data_dir() / ws.config.name]
    skip = (ws.config.results_dir / HI.STEP, data_dir() / ws.config.name / HI.STEP)
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for root in roots
            for p in sorted(root.rglob("*")) if p.is_file()
            and not any(s in p.parents for s in skip)}


def _by(out, kind):
    return [r for r in out if r["kind"] == kind]


def test_holdout_reads_frozen_knobs_and_committed_rivals(holdout_ws, monkeypatch):
    ws = holdout_ws
    h = _write(ws, "unit_fresh")
    monkeypatch.setattr(ws.config, "holdout", {"name": "unit_fresh"})
    traces_a = ws.test.subset(ws.half_a)
    real_calibrate, real_collect, collected = HO.calibrate, HI.collect, []

    def only_half_a(spec, traces, t):  # the step never recalibrates on the holdout
        assert len(traces) == len(ws.half_a) and np.array_equal(traces.feats, traces_a.feats)
        return real_calibrate(spec, traces, t)

    def collect(graph, queries, *args, **kwargs):
        collected.append(np.array(queries))
        return real_collect(graph, queries, *args, **kwargs)

    monkeypatch.setattr(HO, "calibrate", only_half_a)
    monkeypatch.setattr(HI, "collect", collect)
    for module, fn in ((C.CapSweep, "choose"), (tuned_caps, "choose")):
        monkeypatch.setattr(module, fn, lambda *a, **k: pytest.fail("re-chosen"))
    before = _digests(ws)
    out = HO.run_holdout(ws)
    assert _digests(ws) == before
    assert len(collected) == 1 and np.array_equal(collected[0], h.queries)
    assert estimates_outside(out) == []
    targets = ws.config.curve_targets
    rivals = HI.read_rivals(ws, traces_a)
    specs, rows = HO.row_table(ws, rivals)

    check = _by(out, "holdout_check")[0]
    far = h.nearest_train_cos < NEAR_COS
    assert check["n_far"] == int(far.sum()) and 0 < check["n_far"] < len(far)
    assert check["holdout_digest"] == h.digest() and check["content_check"]["disjoint"]
    assert [r["match"] for r in check["offline_knobs"]] == [True] * len(ws.config.policies)

    knobs = {(r["target"], r["policy"]): r for r in _by(out, "holdout_knob")}
    assert sorted(knobs) == sorted((t, row) for t in targets for row in rows[t])
    for (t, row), r in knobs.items():
        i = rows[t][row][0]
        if i is None:
            assert "knob" not in r and r["read_status"] != "read"
            continue
        spec = specs[i]
        knob = real_calibrate(spec, traces_a, t).knob
        assert r["knob"] == spec.describe(knob) and r["recalibrated"] is False
        assert r["half_a"]["recall_mean"] == pytest.approx(
            float(spec.outcome(traces_a, knob).recall.mean()))
    for t in targets:  # the rivals are the committed records'
        choice = json.loads(Path(rivals["choices"][t]["record"]).read_text())
        assert knobs[t, "one_shot_chosen"]["cap"] == choice["chosen_cap"]
        best = json.loads((ws.config.results_dir / "tuned" / "best" /
                           f"choice_{t}_{TB.RIVAL}.json").read_text())
        assert knobs[t, "one_shot_best"]["row"] == best["chosen_row"]
    assert knobs[0.5, "one_shot_chosen"]["read_status"] == "no cap reaches the target on half A"

    at = {(r["target"], r["policy"]): r for r in _by(out, "holdout")}
    assert sorted(at) == sorted(knobs)
    traces = Traces.load(data_dir() / ws.config.name / HI.STEP / "traces_unit_fresh.npz")
    t = targets[0]
    ours = at_target(counted_curve(specs["budget_beam"], traces), t, "ndist")
    assert at[t, "budget_beam"]["dist_at_target"] == pytest.approx(ours, rel=1e-12)
    pairs = {(r["target"], r["rival"], r["cost"], r["subset"]): r for r in _by(out, "holdout_vs")}
    assert sorted(pairs) == sorted((t, rival, c, s) for t in targets for rival in HO.RIVALS
                                   for c in HO.COSTS for s in HO.SUBSETS)
    read = 0
    for (t, rival, cost, subset), r in pairs.items():
        assert (r["half_b_committed"] is None) == (subset == "far" or rival not in HO.COMMITTED)
        if r["ratio"] is None or subset == "far":
            continue
        key = "dist_at_target" if cost == "ndist" else "exp_at_target"
        assert r["ratio"][0] == pytest.approx(at[t, rival][key] / at[t, "budget_beam"][key])
        read += 1
    assert read > 0
    assert all(pairs[0.5, rival, c, s]["ratio"] is None for rival in HO.RIVALS
               for c in HO.COSTS for s in HO.SUBSETS)
    runs = json.loads((_folder(ws, "unit_fresh") / "runs.json").read_text())
    assert runs["n_runs"] == 1 and runs["runs"][0]["records_written"] is True
    assert runs["runs"][0]["holdout_digest"] == h.digest()
    table = cli.format_table(HI.STEP, out)
    assert "holdout (a)" in table and "holdout (b, c)" in table


def test_a_second_run_is_refused_and_knobs_never_depend_on_the_holdout(holdout_ws,
                                                                      monkeypatch):
    ws = holdout_ws
    _write(ws, "unit_once", seed=2)
    monkeypatch.setattr(ws.config, "holdout", {"name": "unit_once"})
    first = HO.run_holdout(ws)
    folder = _folder(ws, "unit_once")
    stamps = {p: p.stat().st_mtime_ns for p in folder.rglob("*.json")}
    with pytest.raises(HoldoutRefused, match="--again"):
        HO.run_holdout(ws)
    assert {p: p.stat().st_mtime_ns for p in folder.rglob("*.json")} == stamps
    monkeypatch.setattr(HI, "collect", lambda *a, **k: pytest.fail("traced again"))
    again = HO.run_holdout(ws, again=True)  # reads the cached traces
    runs = json.loads((folder / "runs.json").read_text())
    assert runs["n_runs"] == 2 and [r["again"] for r in runs["runs"]] == [False, True]
    assert _by(again, "holdout_check")[0]["traces_cached"] is True
    assert {r["run"] for r in again if "run" in r} == {2}

    _write(ws, "unit_other", seed=3)  # other holdout queries, the same half-A knobs
    monkeypatch.setattr(ws.config, "holdout", {"name": "unit_other"})
    monkeypatch.setattr(HI, "collect", collect)
    other = HO.run_holdout(ws)
    knob = lambda out: {(r["target"], r["policy"]): r.get("knob")  # noqa: E731
                        for r in _by(out, "holdout_knob")}
    assert knob(first) == knob(again) == knob(other)
    assert _by(other, "holdout_check")[0]["holdout_digest"] != \
        _by(first, "holdout_check")[0]["holdout_digest"]


def _edit_json(path: Path, **fields) -> str:
    old = path.read_text()
    path.write_text(json.dumps({**json.loads(old), **fields}))
    return old


def test_refusals_write_nothing(holdout_ws, monkeypatch):
    ws = holdout_ws
    name = "unit_bad"
    monkeypatch.setattr(ws.config, "holdout", None)
    with pytest.raises(HoldoutRefused, match="names no holdout"):
        HO.run_holdout(ws)
    monkeypatch.setattr(ws.config, "holdout", {"name": name})
    with pytest.raises(HoldoutRefused, match="no holdout file"):
        HO.run_holdout(ws)
    stem = data_dir() / name

    def fresh(**kw):
        for ext in ("npz", "json"):
            Path(f"{stem}.{ext}").unlink(missing_ok=True)
        return _write(ws, name, seed=4, **kw)

    h = fresh()
    _edit_json(Path(f"{stem}.json"), bundle_digest="0" * 64)
    with pytest.raises(HoldoutRefused, match="bundle digest"):
        HO.run_holdout(ws)
    h = fresh()
    np.savez(f"{stem}.npz", queries=h.queries, gt=h.gt, kth=h.kth * 1.5,
             nearest_train_cos=h.nearest_train_cos)
    with pytest.raises(HoldoutRefused, match="digest in its json"):
        HO.run_holdout(ws)
    for ext in ("npz", "json"):
        Path(f"{stem}.{ext}").unlink()
    Holdout(name, h.queries, h.gt, h.kth * 1.5, h.nearest_train_cos, h.meta).save(data_dir())
    with pytest.raises(HoldoutRefused, match="k-th distances"):
        HO.run_holdout(ws)
    fresh(train_rows=[5, 6])
    with pytest.raises(HoldoutRefused, match="shares query vectors"):
        HO.run_holdout(ws)
    h = fresh()
    t = ws.config.targets[0]
    offline = ws.config.results_dir / "offline" / f"{t}_budget_beam.json"
    old = _edit_json(offline, knob=json.loads(offline.read_text())["knob"] * 1.01)
    with pytest.raises(HoldoutRefused, match="cached traces or models"):
        HO.run_holdout(ws)
    offline.write_text(old)
    choice = ws.config.results_dir / "tuned" / "caps" / f"choice_{t}_one_shot.json"
    r = json.loads(choice.read_text())
    old = _edit_json(choice, dist_a_at_target=r["dist_a_at_target"] * (1 + 1e-6))
    with pytest.raises(HoldoutRefused, match="half A"):
        HO.run_holdout(ws)
    choice.write_text(old)
    cache = data_dir() / ws.config.name / HI.STEP / f"traces_{name}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    ws.test.subset(ws.half_a).save(cache)
    cache.with_suffix(".json").write_text(json.dumps({"holdout": "something else"}))
    with pytest.raises(HoldoutRefused, match="move it away"):
        HO.run_holdout(ws)
    assert not _folder(ws, name).exists()


def test_the_holdout_key_stays_out_of_records(monkeypatch):
    for exp in ("msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana"):
        cfg = load_config(REPO / "configs" / f"{exp}.yaml")
        assert cfg.holdout == {"name": "msmarco1m_fresh"}
        resolved = records.resolved(cfg)
        assert "holdout" not in resolved
        committed = REPO / "results" / exp / "tuned" / "caps" / "choice_0.95_one_shot.json"
        if committed.exists():  # configs keep comparing equal to the committed records
            assert json.loads(committed.read_text())["config"] == resolved
    cfg = load_config(REPO / "configs" / "msmarco1m.yaml")
    with pytest.raises(ValueError, match="holdout takes"):
        type(cfg)(**{**{f: getattr(cfg, f) for f in ("name", "dataset")},
                     "holdout": {"name": "x", "extra": 1}})
