"""The microbenchmark command: us per distance for fixed ef, the staged
schedule and the library references, printed only (never a record)."""
import numpy as np

from budget_beam.microbench import bench, format_rows, staged_schedule


def test_staged_schedule_ends_at_the_list_size():
    assert staged_schedule((16, 20, 32, 64), 40) == [16, 20, 32, 40]
    assert staged_schedule((16, 20, 32), 16) == [16]


def test_bench_rows_and_no_records(workspace):
    results = workspace.config.results_dir
    before = sorted(results.rglob("*")) if results.exists() else []
    rows = bench(workspace, 0.95, n_queries=60, reps=1)
    names = [r[1] for r in rows]
    assert names[:3] == ["fixed", "staged", "budget_beam"]
    assert {ref.name for ref in workspace.references()} <= set(names)
    by_name = {r[1]: r for r in rows}
    # The order property: the staged schedule does exactly fixed ef's work.
    assert by_name["staged"][4] == by_name["fixed"][4]
    assert by_name["staged"][3] == by_name["fixed"][3]
    assert all(np.isfinite(r[-1]) and r[-1] > 0 for r in rows)
    lines = format_rows(rows)
    assert len(lines) == len(rows) and lines[0].split()[-1] == "1.000"
    assert (sorted(results.rglob("*")) if results.exists() else []) == before
