import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from my_torch import generator
from my_torch.generator import EXIT_ERROR, EXIT_SUCCESS, HELP, main
from my_torch.serialization import load

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = ROOT / "entrypoints" / "my_torch_generator.py"
BASELINE = ROOT / "configs" / "baseline.conf"
SMALL = """
[network]
input = 3
layers = [{ type = "dense", units = 2 }]

[training]
epochs = 1
batch_size = 2
seed = 7
optimizer = { type = "sgd", lr = 0.1 }
"""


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
    shutil.copy(BASELINE, tmp_path / "baseline.conf")
    (tmp_path / "small.conf").write_text(SMALL)
    (tmp_path / "broken.conf").write_text(SMALL.replace("units = 2", "units = 0"))
    return tmp_path


def outputs(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob("*.nn"))


def test_help_prints_the_subject_usage(workdir: Path) -> None:
    result = run("--help", cwd=workdir)
    assert result.returncode == EXIT_SUCCESS
    assert result.stdout == HELP
    assert result.stderr == ""


def test_three_networks_with_different_weights(workdir: Path) -> None:
    result = run("baseline.conf", "3", cwd=workdir)
    assert result.returncode == EXIT_SUCCESS, result.stderr
    assert result.stdout == result.stderr == ""
    assert outputs(workdir) == ["baseline_1.nn", "baseline_2.nn", "baseline_3.nn"]
    loaded = [load(workdir / f"baseline_{i}.nn") for i in (1, 2, 3)]
    assert [network.seed for network in loaded] == [43, 44, 45]
    weights = [network.network.get_weights()["0.dense.W"] for network in loaded]
    assert not np.array_equal(weights[0], weights[1])
    assert not np.array_equal(weights[1], weights[2])
    assert loaded[0].metadata["encoder"] == "onehot769"
    assert loaded[0].network.param_count() == 769 * 256 + 256 + 256 * 5 + 5


def test_several_configs_and_same_seed_same_network(workdir: Path) -> None:
    assert run("small.conf", "2", "small.conf", "1", cwd=workdir).returncode == EXIT_SUCCESS
    first = (workdir / "small_1.nn").read_bytes()
    assert run("small.conf", "1", cwd=workdir).returncode == EXIT_SUCCESS
    assert (workdir / "small_1.nn").read_bytes() == first
    assert outputs(workdir) == ["small_1.nn", "small_2.nn"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "expected pairs"),
        (["small.conf"], "expected pairs"),
        (["small.conf", "0"], "nb must be a positive integer, got '0'"),
        (["small.conf", "-2"], "nb must be a positive integer"),
        (["small.conf", "two"], "nb must be a positive integer"),
        (["small.conf", "1", "--help", "1"], "--help must be used alone"),
        (["absent.conf", "1"], "absent.conf"),
        (["small.conf", "1", "broken.conf", "1"], r"broken.conf: network.layers\[0\]"),
    ],
    ids=["none", "odd", "zero", "negative", "word", "help", "missing", "invalid-config"],
)
def test_errors_exit_84_on_stderr_and_write_nothing(
    args: list[str], message: str, workdir: Path
) -> None:
    result = run(*args, cwd=workdir)
    assert result.returncode == EXIT_ERROR
    assert result.stdout == ""
    assert result.stderr.startswith("my_torch_generator: ")
    assert re.search(message, result.stderr)
    assert outputs(workdir) == []


def test_main_in_process(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(workdir)
    assert main(["-h"]) == EXIT_SUCCESS
    assert capsys.readouterr().out == HELP
    assert main(["small.conf", "2"]) == EXIT_SUCCESS
    assert outputs(workdir) == ["small_1.nn", "small_2.nn"]
    assert main(["broken.conf", "1"]) == EXIT_ERROR
    assert "network.layers[0]" in capsys.readouterr().err
    assert main(["small.conf"]) == EXIT_ERROR
    assert "USAGE" in capsys.readouterr().err
    assert main(["small.conf", "1", "-h", "1"]) == EXIT_ERROR


def test_unexpected_failures_exit_84(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*args: object, **options: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.chdir(workdir)
    monkeypatch.setattr(generator, "save", broken)
    assert main(["small.conf", "1"]) == EXIT_ERROR
    assert "unexpected error: RuntimeError('boom')" in capsys.readouterr().err
