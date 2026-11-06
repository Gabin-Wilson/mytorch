import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_run import launch, workspace

from analyzer.chessfile import read_chessfile
from analyzer.predict import predict_labels
from analyzer.training import load_network
from tools.bench import mc
from tools.bench.mc import (
    MC_FILE,
    load_mc_experiment,
    markdown,
    plot_mc,
    run_mc,
    uncertainty_bins,
)
from tools.bench.run import ExperimentError

__all__ = ["workspace"]

DROPOUT_VARIANT = """
[variants.dropout]
network.layers = [
  { type = "dense", units = 16, activation = "relu" },
  { type = "dropout", rate = 0.3 },
  { type = "dense", units = 5 },
]
"""
MC_EXPERIMENT = """
[experiment]
id = "e98_mc"
runs = "{runs}"
variant = "dropout"
samples = [0, 1, 4]
bins = 4
"""


@pytest.fixture
def trained(workspace: Path) -> Path:
    path = workspace / "e99.toml"
    path.write_text(path.read_text() + DROPOUT_VARIANT)
    launch(workspace)
    runs = (workspace / "runs" / "e99_test").as_posix()
    (workspace / "e98.toml").write_text(MC_EXPERIMENT.format(runs=runs))
    return workspace


def scored(workspace: Path) -> list[dict[str, Any]]:
    experiment = load_mc_experiment(workspace / "e98.toml")
    return run_mc(experiment, workspace / "splits", workspace / "runs")


def test_scores_match_the_analyzer(trained: Path) -> None:
    results = scored(trained)
    assert [result["seed"] for result in results] == [1, 2]
    entries = read_chessfile(trained / "splits" / "val.txt", require_label=True)
    for result in results:
        source = Path(result["source"])
        metrics = json.loads((source / "metrics.json").read_text())
        assert [score["samples"] for score in result["scores"]] == [0, 1, 4]
        assert result["scores"][0]["accuracy"] == metrics["val"]["accuracy"]
        loaded = load_network(source / "model.nn")
        loaded = replace(loaded, metadata={**loaded.metadata, "mc_samples": 4})
        labels = predict_labels(loaded, entries)
        expected = np.mean(
            [label == entry.label for label, entry in zip(labels, entries, strict=True)]
        )
        assert result["scores"][2]["accuracy"] == pytest.approx(expected)
        uncertainty = result["uncertainty"]
        assert uncertainty["samples"] == 4
        assert sum(uncertainty["count"]) == len(entries)
        assert len(uncertainty["error_rate"]) == 4
        written = trained / "runs" / "e98_mc" / f"dropout_s{result['seed']}" / MC_FILE
        assert json.loads(written.read_text()) == result


def test_uncertainty_groups_have_equal_sizes_despite_ties() -> None:
    values = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    correct = np.array([True, True, True, False, False, False])
    groups = uncertainty_bins(values, correct, 3)
    assert groups["count"] == [2, 2, 2]
    assert groups["error_rate"] == [0.0, 0.5, 1.0]
    assert (groups["low"], groups["high"]) == ([0.0, 0.0, 1.0], [0.0, 0.0, 2.0])
    assert groups["mean_correct"] == 0.0
    assert groups["mean_wrong"] == 1.0


def test_markdown_and_figures(trained: Path, tmp_path: Path) -> None:
    results = scored(trained)
    text = markdown(results)
    assert "| 0 (classique) | 2 |" in text
    assert "| 4 | 2 |" in text
    assert "| 1 | 2 |" in text
    assert "| 1 | 50 |" in text
    paths = plot_mc(results, "e98", tmp_path / "figures")
    assert [path.name for path in paths] == ["e98_mc.png", "e98_uncertainty.png"]
    assert all(path.stat().st_size > 0 for path in paths)


def test_main(trained: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    monkeypatch.setattr(mc, "run_mc", lambda experiment: scored(trained))
    assert mc.main([str(trained / "e98.toml"), "--out", str(trained / "figures")]) == 0
    out = capsys.readouterr().out
    assert "Passes MC" in out
    assert out.strip().endswith("e98_uncertainty.png")
    assert mc.main([str(trained / "absent.toml")]) == mc.EXIT_ERROR


def test_missing_models(trained: Path) -> None:
    path = trained / "e98.toml"
    path.write_text(path.read_text().replace('variant = "dropout"', 'variant = "absent"'))
    with pytest.raises(ExperimentError, match=r"no model\.nn for variant absent"):
        scored(trained)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (('id = "e98_mc"', 'id = ""'), "experiment.id"),
        (("samples = [0, 1, 4]", "samples = [0, -1]"), "experiment.samples"),
        (("samples = [0, 1, 4]", "samples = []"), "experiment.samples"),
        (("bins = 4", "bins = 0"), "experiment.bins"),
        (('variant = "dropout"', "variant = 3"), "experiment.variant"),
        (("bins = 4", "bins = 4\nseeds = [1]"), "unknown entry experiment.seeds"),
    ],
)
def test_invalid_experiments(change: tuple[str, str], message: str, tmp_path: Path) -> None:
    path = tmp_path / "e98.toml"
    path.write_text(MC_EXPERIMENT.format(runs="runs").replace(*change))
    with pytest.raises(ExperimentError, match=message):
        load_mc_experiment(path)
