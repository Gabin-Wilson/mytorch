from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_trial import hpo, workspace

from tools.hpo import plot, random_search, trial
from tools.hpo.plot import best_so_far, compare_table, importance, spearman
from tools.hpo.random_search import plan_random, random_settings
from tools.hpo.trial import Candidate, TrialResult, append_journal, load_journal, load_search

__all__ = ["hpo", "workspace"]


def fake(batch: Sequence[Candidate]) -> list[TrialResult]:
    return [
        TrialResult(
            c.index,
            c.name,
            c.generation,
            dict(c.params),
            0.5 + c.params["lr"] * 10,
            0.5,
            2,
            2,
            1.0,
            1000 * c.params["width"],
            "",
        )
        for c in batch
    ]


def test_trials_are_drawn_before_any_training(hpo: Path) -> None:
    search = load_search(hpo / "space.toml")
    settings = random_settings(search)
    plan = plan_random(search, settings)
    assert [(c.index, c.name, c.generation) for c in plan] == [
        (1, "t1", 0),
        (2, "t2", 0),
        (3, "t3", 0),
        (4, "t4", 0),
    ]
    assert plan == plan_random(search, settings)
    assert plan != plan_random(search, replace(settings, seed=9))
    batches: list[list[Candidate]] = []

    def record(batch: Sequence[Candidate]) -> list[TrialResult]:
        batches.append(list(batch))
        return fake(batch)

    results = random_search.random_search(search, settings, record)
    assert batches == [plan]
    assert [r.name for r in results] == ["t1", "t2", "t3", "t4"]


def test_main_trains_resumes_and_prints_the_table(
    hpo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, folder in (("RUNS_DIR", "runs"), ("SPLITS_DIR", "splits"), ("CACHE_DIR", "cache")):
        monkeypatch.setattr(trial, name, hpo / folder)
    assert random_search.main([str(hpo / "space.toml"), "--top", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert sorted(line.split(":")[0] for line in lines[:4]) == ["t1", "t2", "t3", "t4"]
    assert lines[4].startswith("| Essai | Exactitude val (%) |")
    assert len(lines) == 8
    assert len(load_journal(hpo / "runs" / "hpo_test")) == 4

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("trained again")

    monkeypatch.setattr(trial, "run_job", refuse)
    assert random_search.main([str(hpo / "space.toml"), "--top", "2"]) == 0
    assert capsys.readouterr().out.splitlines() == lines[4:]
    assert random_search.main([str(hpo / "absent.toml")]) == trial.EXIT_ERROR
    assert capsys.readouterr().err.startswith("error: ")


def test_rank_correlation_and_best_so_far() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 25, 90]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) == 0.0
    # Ties share their mean rank: ranks 0.5, 0.5, 2 against 0, 1, 2.
    assert spearman([5, 5, 7], [1, 2, 3]) == pytest.approx(0.866, abs=0.001)
    results = fake(
        [Candidate(i, f"t{i}", 0, {"lr": lr, "width": 8}) for i, lr in enumerate([2, 1, 3], 1)]
    )
    assert best_so_far(results) == [20.5, 20.5, 30.5]


def test_figures_and_tables(hpo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    search = load_search(hpo / "space.toml")
    plan = plan_random(search, random_settings(search))
    results = fake(plan)
    first, second = tmp_path / "runs" / "hpo_a", tmp_path / "runs" / "hpo_b"
    for result in results:
        append_journal(first / trial.JOURNAL, result)
    for result in fake([replace(c, name=f"g{c.index}") for c in plan[:3]]):
        append_journal(second / trial.JOURNAL, result)
    rows = importance(results, search.space)
    assert [row[0] for row in rows] == [*search.space.names(), plot.PARAM_COUNT]
    assert dict((name, rho) for name, rho, _ in rows)["lr"] == pytest.approx(1.0)
    out = tmp_path / "figures"
    space = str(hpo / "space.toml")
    assert plot.main([space, str(first), "--prefix", "h99", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("| Paramètre | Corrélation de rang avec l'exactitude |")
    assert "| lr | +1,00 |" in text
    assert plot.main([space, str(first), str(second), "--prefix", "h98", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| hpo_a | 4 |" in text and "| hpo_b | 3 |" in text
    names = sorted(path.name for path in out.iterdir())
    assert names == ["h98_compare.png", "h99_importance.png", "h99_progress.png"]
    table = compare_table({"a": results})
    best = max(results, key=lambda r: r.score)
    assert f"| {best.name} | essai {best.index} |" in table
    assert plot.main([space, str(tmp_path / "absent"), "--prefix", "h97"]) == trial.EXIT_ERROR
