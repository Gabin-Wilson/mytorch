from pathlib import Path

import pytest

from bonus.visuals.parity import sample_lines, split_line
from bonus.visuals.settings import CONFIG_FILE, SettingsError, load_settings, require


def test_the_shipped_config_loads() -> None:
    settings = load_settings(CONFIG_FILE)
    assert settings["progression"]["steps"]


def test_load_settings_reports_missing_sections(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[paths]\n", encoding="utf-8")
    with pytest.raises(SettingsError, match="missing sections"):
        load_settings(path)


def test_load_settings_reports_a_bad_file(tmp_path: Path) -> None:
    with pytest.raises(SettingsError):
        load_settings(tmp_path / "absent.toml")


def test_require_rejects_booleans_for_integers() -> None:
    with pytest.raises(SettingsError, match="must be a int"):
        require({"count": True}, "count", int, "mistakes")


def test_split_line_separates_fen_and_label() -> None:
    assert split_line("8/8/8/8/8/8/8/8 w - - 0 1 Check White") == (
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "Check White",
    )
    assert split_line("8/8/8/8/8/8/8/8 b") == ("8/8/8/8/8/8/8/8 b", "")


def test_sample_lines_is_seeded_and_bounded(tmp_path: Path) -> None:
    path = tmp_path / "lines.txt"
    path.write_text("\n".join(f"line {i}" for i in range(10)) + "\n", encoding="utf-8")
    assert sample_lines(path, 4, seed=3) == sample_lines(path, 4, seed=3)
    with pytest.raises(SettingsError, match="has 10 positions"):
        sample_lines(path, 11, seed=0)
