import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_run import launch, workspace

from my_torch.serialization import load
from tools.bench import parallel
from tools.bench.parallel import BLAS_THREADS, pool_map, run_many, single_thread_blas
from tools.bench.run import load_experiment, plan_jobs

__all__ = ["workspace"]


def without_time(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: without_time(v) for k, v in value.items() if "seconds" not in k}
    return value


def weights(run: Path) -> dict[str, np.ndarray]:
    return load(run / "model.nn").network.get_weights()


def test_workers_see_a_single_blas_thread() -> None:
    before = {name: os.environ.get(name) for name in BLAS_THREADS}
    assert pool_map(os.getenv, list(BLAS_THREADS), workers=2) == ["1"] * len(BLAS_THREADS)
    assert {name: os.environ.get(name) for name in BLAS_THREADS} == before


def test_environment_is_restored_after_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with pytest.raises(RuntimeError), single_thread_blas():
        assert os.environ["OMP_NUM_THREADS"] == "1"
        raise RuntimeError
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert "MKL_NUM_THREADS" not in os.environ


def test_same_results_with_one_or_several_workers(workspace: Path) -> None:
    jobs = plan_jobs(
        load_experiment(workspace / "e99.toml"),
        workspace / "splits",
        workspace / "runs",
        workspace / "cache",
    )
    sequential = run_many(jobs, workers=1)
    models = [weights(result.directory) for result in sequential]
    concurrent = run_many(jobs, workers=3)
    assert [(r.variant, r.seed) for r in concurrent] == [(r.variant, r.seed) for r in sequential]
    assert [without_time(r.metrics) for r in concurrent] == [
        without_time(r.metrics) for r in sequential
    ]
    # A multithreaded BLAS may sum in another order, so weights only match up to rounding.
    for result, expected in zip(concurrent, models, strict=True):
        actual = weights(result.directory)
        assert actual.keys() == expected.keys()
        for name, values in expected.items():
            np.testing.assert_allclose(actual[name], values, rtol=1e-5, atol=1e-6)


def test_invalid_worker_count() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        pool_map(os.getenv, ["HOME"], workers=0)


def test_benchmark_writes_timing_and_figure(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake(path: Path, count: int, runs_dir: Path) -> list[Any]:
        return launch(workspace)

    monkeypatch.setattr(parallel, "run_experiment", fake)
    figures = workspace / "figures"
    argv = [str(workspace / "e99.toml"), "--workers", "1", "2"]
    argv += ["--runs", str(workspace / "runs"), "--figures", str(figures)]
    assert parallel.main(argv) == 0
    timing = json.loads((workspace / "runs" / "e99_test" / "timing.json").read_text())
    assert timing["workers"] == [1, 2]
    assert timing["runs"] == 4
    assert timing["speedup"][0] == 1.0
    assert timing["identical_results"] is True
    assert (figures / "e99_speedup.png").stat().st_size > 0
    assert "identical results: True" in capsys.readouterr().out


def test_benchmark_reports_errors(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert parallel.main([str(workspace / "absent.toml"), "--workers", "1"]) == parallel.EXIT_ERROR
    assert capsys.readouterr().err.startswith("error: ")
