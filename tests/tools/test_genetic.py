import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_trial import ROOT, hpo, workspace

from tools.hpo import genetic, trial
from tools.hpo.genetic import (
    crossover,
    genetic_search,
    genetic_settings,
    genome,
    mutate,
    mutate_value,
    offspring,
    survivors,
    tournament,
)
from tools.hpo.space import Param, Space, SpaceError
from tools.hpo.trial import Candidate, TrialResult, load_journal, load_search

__all__ = ["hpo", "workspace"]

DRAWS = 5000


def result(index: int, score: float, params: dict[str, Any] | None = None) -> TrialResult:
    return TrialResult(index, f"r{index}", 0, params or {}, score, score, 1, 1, 1.0, 1, "")


def fake(batch: Sequence[Candidate]) -> list[TrialResult]:
    # A higher learning rate scores better, so the search has something to climb.
    return [
        TrialResult(
            c.index,
            c.name,
            c.generation,
            dict(c.params),
            1 - abs(math.log(c.params["lr"] / 0.01)) / 10,
            0.5,
            2,
            2,
            1.0,
            100,
            "",
        )
        for c in batch
    ]


def test_the_repository_settings_give_both_methods_the_same_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(ROOT)
    search = load_search("experiments/hpo_space.toml")
    settings = genetic_settings(search)
    assert (settings.population, settings.elites, settings.generations) == (8, 4, 6)
    assert (
        settings.population + settings.generations * (settings.population - settings.elites) == 32
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("population = 2", "population = 1"), r"genetic\.population"),
        (("elites = 1", "elites = 2"), r"genetic\.elites"),
        (("tournament = 2", "tournament = 3"), r"genetic\.tournament"),
        (("crossover_rate = 0.9", "crossover_rate = 1.5"), r"genetic\.crossover_rate"),
        (("mutation_scale = 0.2", "mutation_scale = 0"), r"genetic\.mutation_scale"),
        (("mutation_rate = 0.5", "mutation_rate = 0.5\nsize = 1"), r"genetic\.size"),
        (("trials = 4", "trials = 2"), "same budget"),
        (("population = 2", "population = 3"), "same budget"),
    ],
)
def test_invalid_settings(change: tuple[str, str], message: str, hpo: Path) -> None:
    path = hpo / "space.toml"
    path.write_text(path.read_text().replace(*change, 1))
    with pytest.raises(SpaceError, match=message):
        genetic_settings(load_search(path))


def test_tournament_favors_the_best() -> None:
    population = [result(i, i / 10) for i in range(1, 6)]
    rng = np.random.default_rng(0)
    assert {tournament(population, 5, rng).index for _ in range(50)} == {5}
    picks = [tournament(population, 1, rng).index for _ in range(DRAWS)]
    assert [picks.count(i) / DRAWS for i in range(1, 6)] == pytest.approx([0.2] * 5, abs=0.02)
    pairs = [tournament(population, 2, rng).index for _ in range(DRAWS)]
    assert pairs.count(5) / DRAWS == pytest.approx(0.4, abs=0.02)
    assert pairs.count(1) == 0


def test_crossover_takes_each_gene_from_either_parent() -> None:
    first = {name: f"a{name}" for name in "abcdef"}
    second = {name: f"b{name}" for name in "abcdef"}
    rng = np.random.default_rng(1)
    children = [crossover(first, second, rng) for _ in range(DRAWS // 5)]
    assert all(list(child) == list(first) for child in children)
    assert all(child[n] in (first[n], second[n]) for child in children for n in first)
    share = np.mean([child[n] == first[n] for child in children for n in first])
    assert share == pytest.approx(0.5, abs=0.02)


def test_mutations_stay_in_the_space(hpo: Path) -> None:
    space = load_search(hpo / "space.toml").space
    rng = np.random.default_rng(2)
    depth, width, activation = space.param("depth"), space.param("width"), space.param("activation")
    assert {mutate_value(depth, 1, 0.2, rng) for _ in range(50)} == {2}
    assert {mutate_value(depth, 2, 0.2, rng) for _ in range(50)} == {1}
    assert {mutate_value(activation, "relu", 0.2, rng) for _ in range(50)} == {"tanh"}
    single = Param("activation", "categorical", choices=("elu",))
    assert mutate_value(single, "elu", 0.2, rng) == "elu"
    widths = [mutate_value(width, 16, 0.2, rng) for _ in range(500)]
    assert all(isinstance(w, int) and w % 4 == 0 and 8 <= w <= 32 for w in widths)
    for name in ("dropout", "lr", "taper"):
        param = space.param(name)
        values = [mutate_value(param, param.low, 0.2, rng) for _ in range(500)]
        assert all(param.low <= value <= param.high for value in values)
        assert len(set(values)) > 100


def test_mutation_rate(hpo: Path) -> None:
    space = load_search(hpo / "space.toml").space
    rng = np.random.default_rng(3)
    params = space.sample(rng)
    assert mutate(params, space, 0.0, 0.2, rng) == params
    changed = mutate(params, space, 1.0, 0.2, rng)
    assert all(changed[name] != params[name] for name in ("depth", "activation", "dropout", "lr"))
    assert params == mutate(params, space, 0.0, 0.2, rng)


def test_a_child_is_never_a_trained_individual(hpo: Path) -> None:
    search = load_search(hpo / "space.toml")
    settings = replace(genetic_settings(search), mutation_rate=0.0, crossover_rate=1.0)
    params = search.space.sample(np.random.default_rng(4))
    population = [result(1, 0.5, params), result(2, 0.6, params)]
    seen = {genome(params)}
    rng = np.random.default_rng(5)
    for _ in range(20):
        child = offspring(population, settings, search.space, rng, seen)
        assert genome(child) not in seen
        seen.add(genome(child))
    tiny = Space((Param("activation", "categorical", choices=("relu", "tanh")),), 8, 4)
    population = [result(1, 0.5, {"activation": "relu"})]
    full = {genome({"activation": "relu"}), genome({"activation": "tanh"})}
    with pytest.raises(SpaceError, match="no new child"):
        offspring(population, replace(settings, tournament=1), tiny, rng, full)


def test_survivors_are_the_best_individuals() -> None:
    population = [result(1, 0.3), result(2, 0.9), result(3, 0.5), result(4, 0.9)]
    assert [r.index for r in survivors(population, 3)] == [2, 4, 3]
    assert survivors(population, 0) == []


def test_generations_follow_the_budget(hpo: Path) -> None:
    search = load_search(hpo / "space.toml")
    settings = replace(genetic_settings(search), population=4, elites=2, generations=5)
    batches: list[list[Candidate]] = []

    def record(batch: Sequence[Candidate]) -> list[TrialResult]:
        batches.append(list(batch))
        return fake(batch)

    results = genetic_search(search, settings, record)
    assert [len(batch) for batch in batches] == [4, 2, 2, 2, 2, 2]
    assert [r.index for r in results] == list(range(1, 15))
    assert [r.generation for r in results] == [0] * 4 + [g for g in range(1, 6) for _ in range(2)]
    assert results[0].name == "g0_01" and results[-1].name == "g5_02"
    assert len({genome(r.params) for r in results}) == len(results)
    assert genetic_search(search, settings, fake) == results
    first = max(r.score for r in results[:4])
    assert max(r.score for r in results) >= first


def test_main_trains_and_replays_the_journal(
    hpo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, folder in (("RUNS_DIR", "runs"), ("SPLITS_DIR", "splits"), ("CACHE_DIR", "cache")):
        monkeypatch.setattr(trial, name, hpo / folder)
    assert genetic.main([str(hpo / "space.toml")]) == 0
    first = capsys.readouterr().out
    assert sum(line.startswith("g") for line in first.splitlines()) == 4
    results = load_journal(hpo / "runs" / "hpo_gtest")
    assert [r.generation for r in results] == [0, 0, 1, 2]

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("trained again")

    monkeypatch.setattr(trial, "run_job", refuse)
    assert genetic.main([str(hpo / "space.toml")]) == 0
    again = capsys.readouterr().out
    assert again == first[first.index("| Essai") :]
