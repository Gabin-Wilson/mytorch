import os
import subprocess
import sys
from pathlib import Path

import pytest

from analyzer.cli import HELP
from analyzer.constants import EXIT_ERROR, EXIT_SUCCESS

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = ROOT / "entrypoints" / "my_torch_analyzer.py"


def run(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(
        [sys.executable, str(ENTRYPOINT), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    (tmp_path / "net.nn").write_bytes(b"")
    (tmp_path / "boards.txt").write_text("8/8/8/8/8/8/8/k1K5 w - - 0 1\n")
    return tmp_path


def test_help_prints_subject_usage(workdir: Path) -> None:
    result = run("--help", cwd=workdir)
    assert result.returncode == EXIT_SUCCESS
    assert result.stdout == HELP
    assert result.stderr == ""


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--verbose", "net.nn", "boards.txt"],
        ["--predict", "--save", "out.nn", "net.nn", "boards.txt"],
        ["--predict", "--train", "net.nn", "boards.txt"],
        ["--predict", "absent.nn", "boards.txt"],
        ["--train", "net.nn", "absent.txt"],
    ],
    ids=[
        "no-arguments",
        "unknown-option",
        "save-without-train",
        "both-modes",
        "no-load",
        "no-chess",
    ],
)
def test_invalid_invocations_exit_84_on_stderr(args: list[str], workdir: Path) -> None:
    result = run(*args, cwd=workdir)
    assert result.returncode == EXIT_ERROR
    assert result.stdout == ""
    assert result.stderr.startswith("my_torch_analyzer: ")


@pytest.mark.parametrize(
    "args",
    [
        ["--predict", "net.nn", "boards.txt"],
        ["net.nn", "boards.txt"],
        ["--train", "net.nn", "boards.txt"],
        ["--train", "--save", "out.nn", "net.nn", "boards.txt"],
    ],
    ids=["predict", "no-mode", "train", "train-save"],
)
def test_valid_invocations_succeed(args: list[str], workdir: Path) -> None:
    result = run(*args, cwd=workdir)
    assert result.returncode == EXIT_SUCCESS
    assert result.stdout == ""
    assert result.stderr == ""
