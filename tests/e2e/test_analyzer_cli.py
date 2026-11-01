import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analyzer.cli import HELP
from analyzer.constants import EXIT_ERROR, EXIT_SUCCESS
from my_torch.network import build_network
from my_torch.serialization import load, save
from my_torch.trainer import TrainConfig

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


EPOCHS = 2
LABELS = ("Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black")
BOARDS = """rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3 Checkmate Black
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing
rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1 Nothing
rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3 Check White
8/8/8/8/8/8/8/k1K5 w - - 0 1 Nothing
"""


def write_network(path: Path, inputs: int = 769) -> None:
    spec = {"input": inputs, "layers": [{"type": "dense", "units": 5}]}
    metadata = {"encoder": "onehot769", "labels": "full5"}
    training = {
        "epochs": EPOCHS,
        "batch_size": 2,
        "seed": 0,
        "optimizer": {"type": "sgd", "lr": 0.1},
    }
    network = build_network(spec, np.random.default_rng(0), metadata)
    save(path, network, TrainConfig.from_dict(training), seed=0)


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    write_network(tmp_path / "net.nn")
    write_network(tmp_path / "wide.nn", inputs=768)
    (tmp_path / "boards.txt").write_text(BOARDS)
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
        ["--train", "boards.txt", "boards.txt"],
        ["--train", "wide.nn", "boards.txt"],
    ],
    ids=[
        "no-arguments",
        "unknown-option",
        "save-without-train",
        "both-modes",
        "no-load",
        "no-chess",
        "not-a-network",
        "incompatible-network",
    ],
)
def test_invalid_invocations_exit_84_on_stderr(args: list[str], workdir: Path) -> None:
    result = run(*args, cwd=workdir)
    assert result.returncode == EXIT_ERROR
    assert result.stdout == ""
    assert result.stderr.startswith("my_torch_analyzer: ")


@pytest.mark.parametrize(
    "args",
    [["--predict", "net.nn", "boards.txt"], ["net.nn", "boards.txt"]],
    ids=["predict", "no-mode"],
)
def test_valid_predictions_succeed(args: list[str], workdir: Path) -> None:
    result = run(*args, cwd=workdir)
    assert result.returncode == EXIT_SUCCESS
    assert result.stderr == ""
    assert len(result.stdout.splitlines()) == len(BOARDS.splitlines())
    assert set(result.stdout.splitlines()) <= set(LABELS)


def test_predictions_follow_the_file_order(workdir: Path) -> None:
    lines = BOARDS.splitlines()
    forward = run("--predict", "net.nn", "boards.txt", cwd=workdir).stdout.splitlines()
    (workdir / "reversed.txt").write_text("\n".join(reversed(lines)) + "\n")
    backward = run("--predict", "net.nn", "reversed.txt", cwd=workdir).stdout.splitlines()
    assert backward == forward[::-1]


def test_invalid_board_prints_no_prediction(workdir: Path) -> None:
    (workdir / "bad.txt").write_text(BOARDS + "8/8/8 w\n")
    result = run("--predict", "net.nn", "bad.txt", cwd=workdir)
    assert result.returncode == EXIT_ERROR
    assert result.stdout == ""
    assert "line 6" in result.stderr


@pytest.mark.parametrize(
    ("args", "saved"),
    [
        (["--train", "net.nn", "boards.txt"], "net.nn"),
        (["--train", "--save", "out.nn", "net.nn", "boards.txt"], "out.nn"),
    ],
    ids=["train", "train-save"],
)
def test_training_saves_a_loadable_network(args: list[str], saved: str, workdir: Path) -> None:
    result = run(*args, cwd=workdir)
    assert result.returncode == EXIT_SUCCESS, result.stderr
    assert result.stderr == ""
    assert [line.split()[1] for line in result.stdout.splitlines()] == ["1/2", "2/2"]
    assert load(workdir / saved).trained["epochs"] == EPOCHS
