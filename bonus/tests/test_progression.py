import json
from pathlib import Path

import pytest

from bonus.visuals.progression import DATA_NAME, FIGURE_NAME, build, load_step, score
from bonus.visuals.settings import SettingsError

STEP = {"id": "E01", "runs": "e01", "variant": "ref", "decision": "D1", "fr": "a", "en": "b"}


def write_run(folder: Path, variant: str, seed: int, val: float, test: float | None) -> None:
    run = folder / f"{variant}_s{seed}"
    run.mkdir(parents=True)
    metrics = {"variant": variant, "seed": seed, "val": {"accuracy": val}}
    if test is not None:
        metrics["test"] = {"accuracy": test}
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run / "history.json").write_text(json.dumps({"epochs": []}), encoding="utf-8")


def test_score_is_in_percent() -> None:
    result = score([0.5, 0.7])
    assert result.seeds == [50.0, 70.0]
    assert result.mean == pytest.approx(60.0)


def test_load_step_keeps_only_its_variant(tmp_path: Path) -> None:
    write_run(tmp_path / "e01", "ref", 1, 0.8, None)
    write_run(tmp_path / "e01", "ref", 2, 0.9, None)
    write_run(tmp_path / "e01", "other", 1, 0.1, None)
    step = load_step(STEP, tmp_path)
    assert step.val.mean == pytest.approx(85.0)
    assert step.test is None


def test_load_step_reads_test_when_every_run_has_it(tmp_path: Path) -> None:
    write_run(tmp_path / "e01", "ref", 1, 0.8, 0.7)
    write_run(tmp_path / "e01", "ref", 2, 0.9, 0.8)
    assert load_step(STEP, tmp_path).test.mean == pytest.approx(75.0)


def test_load_step_rejects_a_missing_variant(tmp_path: Path) -> None:
    write_run(tmp_path / "e01", "other", 1, 0.8, None)
    with pytest.raises(SettingsError, match="no run of variant"):
        load_step(STEP, tmp_path)


def test_load_step_rejects_a_missing_field(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="decision"):
        load_step({**STEP, "decision": None}, tmp_path)


def test_build_writes_figure_and_data(tmp_path: Path) -> None:
    write_run(tmp_path / "runs" / "e01", "ref", 1, 0.8, None)
    write_run(tmp_path / "runs" / "e02", "ref", 1, 0.9, 0.85)
    settings = {
        "paths": {
            "runs": str(tmp_path / "runs"),
            "figures": str(tmp_path / "figures"),
            "web_data": str(tmp_path / "data"),
        },
        "progression": {
            "steps": [STEP, {**STEP, "id": "E02", "runs": "e02"}],
            "tried": [{"id": "E03", "fr": "init", "en": "init"}],
        },
    }
    build(settings)
    assert (tmp_path / "figures" / FIGURE_NAME).stat().st_size > 0
    data = json.loads((tmp_path / "data" / DATA_NAME).read_text(encoding="utf-8"))
    assert [step["id"] for step in data["steps"]] == ["E01", "E02"]
    assert data["steps"][1]["test"]["mean"] == pytest.approx(85.0)
    assert data["tried"][0]["id"] == "E03"


def test_build_rejects_no_step() -> None:
    with pytest.raises(SettingsError, match="empty"):
        build({"paths": {"runs": "runs"}, "progression": {"steps": []}})
