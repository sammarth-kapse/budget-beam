"""Records carry the resolved config, the commit, a dirty flag and the machine."""
import json
import platform
import subprocess

from budget_beam import records
from budget_beam.experiments.setup import ExperimentConfig


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _state(monkeypatch, repo):
    monkeypatch.setattr(records, "REPO", repo)
    records.code_state.cache_clear()
    try:
        return records.code_state()
    finally:
        records.code_state.cache_clear()


def test_dirty_flag_ignores_what_runs_write(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "code.py").write_text("x = 1\n")
    (repo / "results" / "old.json").write_text("{}\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")

    clean = _state(monkeypatch, repo)
    assert clean["git_dirty"] is False and len(clean["git_sha"]) >= 7
    (repo / "results" / "old.json").write_text('{"new": 1}\n')   # a run rewrote a record
    (repo / "results" / "new.json").write_text("{}\n")
    assert _state(monkeypatch, repo)["git_dirty"] is False
    assert "WARNING" not in capsys.readouterr().err

    (repo / "code.py").write_text("x = 2\n")                    # the code itself changed
    dirty = _state(monkeypatch, repo)
    assert dirty["git_dirty"] is True and dirty["git_dirty_paths"] == ["code.py"]
    assert "WARNING: uncommitted changes" in capsys.readouterr().err
    (repo / "notes.py").write_text("")                          # an untracked source file
    assert "notes.py" in _state(monkeypatch, repo)["git_dirty_paths"]


def test_outside_a_repository_the_commit_is_unknown(tmp_path, monkeypatch):
    state = _state(monkeypatch, tmp_path)
    assert state["git_sha"] == "unknown" and state["git_dirty"] is None


def test_every_record_has_config_commit_and_machine(tmp_path):
    cfg = ExperimentConfig(name="x", dataset={"name": "d", "source": "synthetic"},
                           timing={"max_queries": 10})
    path = records.write_record(tmp_path, "r", config=cfg, value=1.5)
    record = json.loads(path.read_text())
    assert record["value"] == 1.5
    assert record["config"]["timing"] == {"reps": 5, "max_queries": 10}  # resolved
    assert record["config"]["grid"][0] == 16 and record["config"]["references"] is None
    for key in ("git_sha", "git_dirty", "chip", "machine", "system", "cpu_count", "date"):
        assert key in record
    assert platform.node() not in json.dumps(record)  # no host name is stored


def test_workspace_records_include_the_query_split_check(workspace, tmp_path):
    path = workspace.record(tmp_path, "r", value=1)
    record = json.loads(path.read_text())
    assert record["query_split"]["disjoint"] is True
    assert record["config"]["name"] == workspace.config.name
