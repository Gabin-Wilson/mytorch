import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_run import workspace

from tools.hpo import trial
from tools.hpo.space import SpaceError, mlp_layers
from tools.hpo.trial import (
    JOURNAL,
    Candidate,
    Runner,
    load_journal,
    load_search,
    markdown,
    method_table,
    read_journal,
    run_trial,
)

__all__ = ["workspace"]

ROOT = Path(__file__).resolve().parents[2]
SPACE = """
[search]
base = "{base}"
seed = 3
trials = 4

[budget]
train_fraction = 0.5
max_epochs = 2

[template]
min_units = 8
units_step = 4

[params]
depth = {{ type = "uniform", low = 1, high = 2, step = 1 }}
width = {{ type = "log_uniform", low = 8, high = 32, step = 4 }}
taper = {{ type = "uniform", low = 0.5, high = 1.0 }}
activation = {{ type = "categorical", choices = ["relu", "tanh"] }}
dropout = {{ type = "uniform", low = 0.0, high = 0.3 }}
lr = {{ type = "log_uniform", low = 0.001, high = 0.01, key = "training.optimizer.lr" }}
batch_size = {{ type = "categorical", choices = [32, 64], key = "training.batch_size" }}

[random]
id = "hpo_test"
seed = 5

[genetic]
id = "hpo_gtest"
seed = 6
population = 2
elites = 1
tournament = 2
crossover_rate = 0.9
mutation_rate = 0.5
mutation_scale = 0.2
"""


@pytest.fixture
def hpo(workspace: Path) -> Path:
    base = (workspace / "base.conf").as_posix()
    (workspace / "space.toml").write_text(SPACE.format(base=base))
    return workspace


def candidates(path: Path, count: int, seed: int = 0) -> list[Candidate]:
    space = load_search(path).space
    rng = np.random.default_rng(seed)
    return [Candidate(i, f"c{i}", 0, space.sample(rng)) for i in range(1, count + 1)]


def runner(hpo: Path, workers: int = 1, name: str = "hpo_test") -> Runner:
    search = load_search(hpo / "space.toml")
    return Runner(search, hpo / "runs" / name, workers, "numpy", hpo / "splits", hpo / "cache")


def test_a_trial_is_a_run_scored_on_validation(hpo: Path) -> None:
    search = load_search(hpo / "space.toml")
    params = candidates(hpo / "space.toml", 1)[0].params
    runs = hpo / "runs" / "hpo_test"
    result = run_trial(
        params,
        search.budget,
        7,
        search=search,
        name="one",
        runs_dir=runs,
        splits_dir=hpo / "splits",
        cache_dir=hpo / "cache",
    )
    directory = runs / "one_s7"
    assert result.directory == directory.as_posix()
    assert sorted(p.name for p in directory.iterdir()) == [
        "config.json",
        "history.json",
        "metrics.json",
        "model.nn",
    ]
    metrics = json.loads((directory / "metrics.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    assert "test" not in metrics
    assert (metrics["experiment"], metrics["variant"], metrics["seed"]) == ("hpo_test", "one", 7)
    assert result.score == metrics["val"]["accuracy"]
    assert result.epochs == metrics["epochs"] <= 2
    assert metrics["train_size"] == pytest.approx(450, abs=3)
    assert config["network"]["layers"] == mlp_layers(params, search.space, 5)
    assert config["training"]["optimizer"]["lr"] == params["lr"]
    assert config["training"]["batch_size"] == params["batch_size"]
    assert (config["training"]["seed"], config["training"]["epochs"]) == (7, 2)


def test_the_journal_resumes_a_search(hpo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = candidates(hpo / "space.toml", 2)
    seen: list[str] = []
    first = runner(hpo).evaluate(batch, lambda result: seen.append(result.name))
    assert [r.name for r in first] == seen == ["c1", "c2"]
    assert [r.index for r in first] == [1, 2]
    journal = hpo / "runs" / "hpo_test" / JOURNAL
    assert len(journal.read_text().splitlines()) == 2
    assert read_journal(journal) == {r.name: r for r in first}

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("trained again")

    monkeypatch.setattr(trial, "run_job", refuse)
    assert runner(hpo).evaluate(batch) == first
    assert load_journal(hpo / "runs" / "hpo_test") == first
    other = [Candidate(1, "c1", 0, {**batch[0].params, "lr": 0.005})]
    with pytest.raises(SpaceError, match="c1 has other parameters"):
        runner(hpo).evaluate(other)


def test_trials_in_parallel_match_a_sequential_search(hpo: Path) -> None:
    batch = candidates(hpo / "space.toml", 2, seed=1)
    alone = runner(hpo, 1, "alone").evaluate(batch)
    together = runner(hpo, 2, "together").evaluate(batch)
    assert [(r.name, r.score, r.epochs) for r in alone] == [
        (r.name, r.score, r.epochs) for r in together
    ]
    with pytest.raises(ValueError, match="workers"):
        runner(hpo, 0, "none").evaluate(batch)


def test_the_search_file_of_the_repository_follows_d26(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    search = load_search("experiments/hpo_space.toml")
    space = search.space
    assert (search.trials, search.seed) == (32, 1)
    assert (search.budget.train_fraction, search.budget.max_epochs) == (1.0, 20)
    assert (space.param("depth").low, space.param("depth").high) == (2, 4)
    assert (space.min_units, space.param("width").high) == (256, 1024)
    assert space.param("activation").choices == ("elu",)
    assert (space.param("dropout").low, space.param("dropout").high) == (0.0, 0.3)
    assert (space.param("lr").low, space.param("lr").high) == (0.0005, 0.003)
    assert space.param("batch_size").choices == (128, 256, 512)
    assert max(space.param("weight_decay").choices) == 1e-5
    assert search.base["metadata"]["augment"] == ["mirror"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("[random]", "[other]\n[random]"), "other: unknown section"),
        (("trials = 4", "trials = 0"), r"search\.trials"),
        (("seed = 3", "seed = -1"), r"search\.seed"),
        (("seed = 3", "seed = 3\nworkers = 2"), r"search\.workers"),
        (("train_fraction = 0.5", "train_fraction = 2"), r"budget\.train_fraction"),
        (("max_epochs = 2", "max_epochs = 2.5"), r"budget\.max_epochs"),
        (("training.batch_size", "training.batchsize"), "invalid trial config"),
        (("base = ", 'base = "absent.conf"\nold = '), r"search\.old"),
    ],
)
def test_invalid_search_files(change: tuple[str, str], message: str, hpo: Path) -> None:
    path = hpo / "space.toml"
    path.write_text(path.read_text().replace(*change, 1))
    with pytest.raises(SpaceError, match=message):
        load_search(path)


def test_missing_base_and_method_tables(hpo: Path) -> None:
    path = hpo / "space.toml"
    text = path.read_text()
    path.write_text(text.replace((hpo / "base.conf").as_posix(), "absent.conf"))
    with pytest.raises(SpaceError, match=r"search\.base absent\.conf"):
        load_search(path)
    path.write_text(text.replace('id = "hpo_test"', 'id = ""'))
    with pytest.raises(SpaceError, match=r"random\.id"):
        method_table(load_search(path), "random", ("id", "seed"))
    path.write_text(text.replace("seed = 5", "seed = 5\nsize = 3"))
    with pytest.raises(SpaceError, match=r"random\.size"):
        method_table(load_search(path), "random", ("id", "seed"))


def test_markdown_ranks_the_trials(hpo: Path) -> None:
    results = runner(hpo).evaluate(candidates(hpo / "space.toml", 2))
    space = load_search(hpo / "space.toml").space
    lines = markdown(results, space).splitlines()
    assert lines[0].startswith("| Essai | Exactitude val (%) | F1 macro val (%) | Couches |")
    assert "| activation | dropout | lr | batch_size | Époques |" in lines[0]
    best = max(results, key=lambda r: r.score)
    assert lines[2].startswith(f"| {best.name} | ")
    assert len(lines) == 4
    assert len(markdown(results, space, top=1).splitlines()) == 3
