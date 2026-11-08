import functools
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.bench import run
from tools.bench.evaluate import FULL_LABELS, evaluate
from tools.bench.run import SETTINGS, ExperimentError, load_experiment, run_experiment, subset

ROOT = Path(__file__).resolve().parents[2]
SPLIT_SIZES = {"train": 900, "val": 200, "test": 200}
FINGERPRINT = "test-split"
BASE = """
[network]
input = 769
layers = [{ type = "dense", units = 16, activation = "relu" }, { type = "dense", units = 5 }]

[training]
epochs = 5
batch_size = 64
seed = 0
optimizer = { type = "adam", lr = 0.003 }
early_stopping = { patience = 3 }

[metadata]
encoder = "onehot769"
labels = "full5"
"""
EXPERIMENT = """
[experiment]
id = "e99_test"
base = "{base}"
seeds = [1, 2]
eval_test = true
train_fraction = 0.5
max_epochs = 2

[variants.reference]

[variants.wide]
network.layers = [
  {{ type = "dense", units = 32, activation = "tanh" }},
  {{ type = "dense", units = 5 }},
]
"""


@functools.cache
def archive_lines() -> tuple[str, ...]:
    lines: list[str] = []
    with tarfile.open(ROOT / "datasets" / "dataset.tar.xz", "r:xz") as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            if member.isfile():
                lines.extend(archive.extractfile(member).read().decode().splitlines()[:150])
    return tuple(lines)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    lines = list(archive_lines())
    np.random.default_rng(0).shuffle(lines)
    splits = tmp_path / "splits"
    splits.mkdir()
    start = 0
    for name, size in SPLIT_SIZES.items():
        (splits / f"{name}.txt").write_text("\n".join(lines[start : start + size]) + "\n")
        start += size
    (splits / "manifest.json").write_text(json.dumps({"fingerprint": FINGERPRINT}))
    (tmp_path / "base.conf").write_text(BASE)
    base = (tmp_path / "base.conf").as_posix()
    (tmp_path / "e99.toml").write_text(EXPERIMENT.format(base=base))
    return tmp_path


def launch(workspace: Path) -> list[run.RunResult]:
    return run_experiment(
        workspace / "e99.toml",
        splits_dir=workspace / "splits",
        runs_dir=workspace / "runs",
        cache_dir=workspace / "cache",
    )


def test_every_variant_and_seed_is_run(workspace: Path) -> None:
    results = launch(workspace)
    assert [(r.variant, r.seed) for r in results] == [
        ("reference", 1),
        ("reference", 2),
        ("wide", 1),
        ("wide", 2),
    ]
    for result in results:
        files = sorted(path.name for path in result.directory.iterdir())
        assert files == ["config.json", "history.json", "metrics.json", "model.nn"]
        assert (
            result.directory == workspace / "runs" / "e99_test" / f"{result.variant}_s{result.seed}"
        )


def test_config_history_and_metrics(workspace: Path) -> None:
    result = launch(workspace)[2]
    config = json.loads((result.directory / "config.json").read_text())
    assert (result.variant, config["training"]["seed"]) == ("wide", 1)
    assert config["training"]["epochs"] == 2
    assert config["network"]["layers"][0]["activation"] == "tanh"
    history = json.loads((result.directory / "history.json").read_text())
    assert len(history["epochs"]) <= 2
    metrics = json.loads((result.directory / "metrics.json").read_text())
    assert metrics == result.metrics
    assert metrics["split_fingerprint"] == FINGERPRINT
    assert metrics["train_size"] == pytest.approx(SPLIT_SIZES["train"] / 2, abs=3)
    assert metrics["params"] == 769 * 32 + 32 + 32 * 5 + 5
    assert metrics["train_seconds"] > 0
    for split in ("val", "test"):
        assert set(metrics[split]["per_class"]) == set(FULL_LABELS)
        assert set(metrics[split]["buckets"]) <= {"10_pieces", "20_pieces", "many_pieces"}
        assert 0 <= metrics[split]["accuracy"] <= 1


def test_runs_are_reproducible_and_match_evaluate(workspace: Path) -> None:
    first = launch(workspace)[0]
    first_metrics = {key: value for key, value in first.metrics.items() if "seconds" not in key}
    second = launch(workspace)[0]
    second_metrics = {key: value for key, value in second.metrics.items() if "seconds" not in key}
    for metrics in (first_metrics, second_metrics):
        for split in ("val", "test"):
            metrics[split] = {k: v for k, v in metrics[split].items() if k != "seconds"}
    assert first_metrics == second_metrics
    direct = evaluate(first.directory / "model.nn", workspace / "splits" / "val.txt")
    assert direct.report.accuracy == first.metrics["val"]["accuracy"]


def test_training_goes_through_the_cache_and_the_analyzer_path(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    for name in ("training_data", "eval_data", "train_network"):
        original = getattr(run, name)

        def spy(*args: Any, _name: str = name, _original: Any = original, **kwargs: Any) -> Any:
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(run, name, spy)
    launch(workspace)
    assert calls.count("train_network") == 4
    assert calls.count("training_data") == calls.count("eval_data") == 4
    assert any((workspace / "cache").glob("*.npz"))


def test_a_variant_overrides_the_train_fraction_and_the_epochs(workspace: Path) -> None:
    path = workspace / "e99.toml"
    path.write_text(
        path.read_text()
        + "\n[variants.small]\nexperiment.train_fraction = 0.25\nexperiment.max_epochs = 1\n"
    )
    jobs = run.plan_jobs(
        load_experiment(path), workspace / "splits", workspace / "runs", workspace / "cache"
    )
    small = [job for job in jobs if job.variant == "small"]
    assert [job.train_fraction for job in small] == [0.25, 0.25]
    assert [job.config["training"]["epochs"] for job in small] == [1, 1]
    assert all(SETTINGS not in job.config for job in small)
    others = [job for job in jobs if job.variant != "small"]
    assert {(job.train_fraction, job.config["training"]["epochs"]) for job in others} == {(0.5, 2)}
    result = run.run_job(small[0])
    assert result.metrics["train_size"] == pytest.approx(SPLIT_SIZES["train"] / 4, abs=3)
    assert result.metrics["epochs"] == 1


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ("experiment.train_fraction = 1.5", r"invalid variants\.bad\.experiment\.train_fraction"),
        ("experiment.max_epochs = true", r"invalid variants\.bad\.experiment\.max_epochs"),
        ('experiment.backend = "torch"', r"invalid variants\.bad\.experiment\.backend"),
        ("experiment.seeds = [3]", r"unknown entry variants\.bad\.experiment\.seeds"),
        ('experiment = "small"', r"invalid variants\.bad\.experiment"),
    ],
)
def test_invalid_variant_settings(settings: str, message: str, workspace: Path) -> None:
    path = workspace / "e99.toml"
    path.write_text(path.read_text() + f"\n[variants.bad]\n{settings}\n")
    with pytest.raises(ExperimentError, match=message):
        load_experiment(path)


def test_the_backend_comes_from_the_command_line_or_the_variant(workspace: Path) -> None:
    path = workspace / "e99.toml"
    path.write_text(path.read_text() + '\n[variants.gpu]\nexperiment.backend = "cupy"\n')
    experiment = load_experiment(path)
    places = (workspace / "splits", workspace / "runs", workspace / "cache")
    default = {(job.variant, job.backend) for job in run.plan_jobs(experiment, *places)}
    assert default == {("reference", "numpy"), ("wide", "numpy"), ("gpu", "cupy")}
    chosen = {(job.variant, job.backend) for job in run.plan_jobs(experiment, *places, "cupy")}
    assert chosen == {("reference", "cupy"), ("wide", "cupy"), ("gpu", "cupy")}
    numpy_job = next(job for job in run.plan_jobs(experiment, *places) if job.backend == "numpy")
    assert run.run_job(numpy_job).metrics["backend"] == "numpy"


def test_subset_is_stratified_and_fixed() -> None:
    labels = np.array([0] * 80 + [1] * 20)
    features = np.arange(100)[:, None]
    kept_x, kept_y = subset((features, labels), 0.25)
    assert np.bincount(kept_y).tolist() == [20, 5]
    np.testing.assert_array_equal(kept_x[:, 0], np.sort(kept_x[:, 0]))
    np.testing.assert_array_equal(subset((features, labels), 0.25)[0], kept_x)
    assert subset((features, labels), 1.0)[0] is features


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (('id = "e99_test"', 'id = ""'), "experiment.id"),
        (("seeds = [1, 2]", "seeds = []"), "experiment.seeds"),
        (("train_fraction = 0.5", "train_fraction = 0"), "experiment.train_fraction"),
        (("max_epochs = 2", "max_epochs = -1"), "experiment.max_epochs"),
        (("eval_test = true", "eval_test = 1"), "experiment.eval_test"),
        (("max_epochs = 2", "max_epochs = 2\nworkers = 3"), "experiment.workers"),
        (("[variants.reference]", "[other]"), "unknown entry other"),
    ],
)
def test_invalid_experiments(change: tuple[str, str], message: str, workspace: Path) -> None:
    path = workspace / "e99.toml"
    path.write_text(path.read_text().replace(*change))
    with pytest.raises(ExperimentError, match=message):
        load_experiment(path)


def test_invalid_variant_names_the_variant(workspace: Path) -> None:
    path = workspace / "e99.toml"
    path.write_text(
        path.read_text() + '\n[variants.bad]\ntraining.optimizer = { type = "x", lr = 1 }\n'
    )
    with pytest.raises(ExperimentError, match=r"variant bad: training\.optimizer"):
        launch(workspace)


def test_main_prints_one_line_per_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[int, str, bool]] = []

    def fake(path: Path, count: int, backend_name: str, resume: bool) -> list[run.RunResult]:
        calls.append((count, backend_name, resume))
        return launch(workspace)

    monkeypatch.setattr(run, "run_experiment", fake)
    assert run.main([str(workspace / "e99.toml"), "--workers", "3", "--backend", "cupy"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    assert lines[0].startswith("e99_test reference s1: val accuracy ")
    assert run.main([str(workspace / "e99.toml"), "--resume"]) == 0
    assert calls == [(3, "cupy", False), (1, "numpy", True)]


def test_main_reports_errors(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run.main([str(workspace / "absent.toml")]) == run.EXIT_ERROR
    assert capsys.readouterr().err.startswith("error: ")


def resumed_launch(workspace: Path) -> list[run.RunResult]:
    return run_experiment(
        workspace / "e99.toml",
        splits_dir=workspace / "splits",
        runs_dir=workspace / "runs",
        cache_dir=workspace / "cache",
        resume=True,
    )


def without_seconds(data: Any) -> Any:
    if isinstance(data, dict):
        return {k: without_seconds(v) for k, v in data.items() if "seconds" not in k}
    if isinstance(data, list):
        return [without_seconds(item) for item in data]
    return data


class StopTrainingError(Exception):
    pass


def single_job(workspace: Path, runs_dir: str, resume: bool) -> run.Job:
    text = EXPERIMENT.replace("max_epochs = 2", "max_epochs = 4").replace("[1, 2]", "[1]")
    (workspace / "e98.toml").write_text(text.format(base=(workspace / "base.conf").as_posix()))
    jobs = run.plan_jobs(
        load_experiment(workspace / "e98.toml"),
        workspace / "splits",
        workspace / runs_dir,
        workspace / "cache",
        resume=resume,
    )
    return jobs[0]


def interrupt(monkeypatch: pytest.MonkeyPatch, epoch: int) -> None:
    original = run.train_network

    def stop(log: Any) -> None:
        if log.epoch == epoch:
            raise StopTrainingError

    def interrupted(loaded: Any, train: Any, val: Any, checkpoint: Path) -> Any:
        return original(loaded, train, val, [stop], checkpoint)

    monkeypatch.setattr(run, "train_network", interrupted)


def test_resume_keeps_the_finished_runs(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = launch(workspace)
    monkeypatch.setattr(run, "train_network", None)
    again = resumed_launch(workspace)
    assert [r.metrics for r in again] == [r.metrics for r in first]


def test_an_interrupted_run_resumes_from_its_checkpoint(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = run.run_job(single_job(workspace, "straight", resume=False))
    job = single_job(workspace, "runs", resume=True)
    with monkeypatch.context() as patch:
        interrupt(patch, epoch=3)
        with pytest.raises(StopTrainingError):
            run.run_job(job)
    checkpoint = job.output / run.CHECKPOINT
    assert len(run.read_meta(checkpoint)["logs"]) == 2
    result = run.run_job(job)
    assert not checkpoint.exists()
    assert without_seconds(result.metrics) == without_seconds(expected.metrics)
    history = json.loads((job.output / "history.json").read_text())
    straight = json.loads((expected.directory / "history.json").read_text())
    assert without_seconds(history) == without_seconds(straight)


def test_without_resume_a_checkpoint_is_dropped(workspace: Path) -> None:
    job = single_job(workspace, "runs", resume=False)
    job.output.mkdir(parents=True)
    (job.output / run.CHECKPOINT).write_text("left by an old run")
    run.run_job(job)
    assert not (job.output / run.CHECKPOINT).exists()
    broken = single_job(workspace, "other", resume=True)
    broken.output.mkdir(parents=True)
    (broken.output / run.CHECKPOINT).write_text("left by an old run")
    with pytest.raises(ValueError, match="unreadable checkpoint"):
        run.run_job(broken)


def test_resume_refuses_a_run_of_another_config(workspace: Path) -> None:
    launch(workspace)
    base = workspace / "base.conf"
    base.write_text(BASE.replace("lr = 0.003", "lr = 0.001"))
    with pytest.raises(ExperimentError, match="another config"):
        resumed_launch(workspace)
