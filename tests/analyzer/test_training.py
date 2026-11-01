import functools
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from analyzer.chessfile import Entry, read_chessfile
from analyzer.constants import EXIT_ERROR, EXIT_SUCCESS
from analyzer.errors import AnalyzerError
from analyzer.fen import parse_fen
from analyzer.main import main
from analyzer.training import check_compatible, load_network, progress, split_entries
from my_torch.network import build_network
from my_torch.serialization import LoadedNetwork, load, save
from my_torch.trainer import EpochLog, TrainConfig

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "datasets" / "dataset.tar.xz"
SAMPLE_LINES = 5000
TRAINING = {
    "epochs": 4,
    "batch_size": 64,
    "seed": 3,
    "val_ratio": 0.1,
    "optimizer": {"type": "adam", "lr": 0.002},
    "early_stopping": {"patience": 3},
}


@functools.cache
def dataset_sample(count: int) -> tuple[str, ...]:
    lines: list[str] = []
    with tarfile.open(ARCHIVE, "r:xz") as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            if member.isfile():
                lines.extend(archive.extractfile(member).read().decode().splitlines())
    step = len(lines) // count
    return tuple(lines[::step][:count])


def network_file(
    path: Path, inputs: int = 769, outputs: int = 5, metadata: dict[str, Any] | None = None
) -> Path:
    hidden = {"type": "dense", "units": 32, "activation": "relu"}
    spec = {"input": inputs, "layers": [hidden, {"type": "dense", "units": outputs}]}
    meta = {"encoder": "onehot769", "labels": "full5"} if metadata is None else metadata
    network = build_network(spec, np.random.default_rng(0), meta)
    save(path, network, TrainConfig.from_dict(TRAINING), seed=0)
    return path


def entry(label: str, line_no: int) -> Entry:
    return Entry(parse_fen("8/8/8/8/8/8/8/k1K5 b"), label, line_no)


def test_split_is_stratified_complete_and_reproducible() -> None:
    nothing = [entry("Nothing", i) for i in range(60)]
    entries = nothing + [entry("Check White", 60 + i) for i in range(40)]
    train, val = split_entries(entries, 0.25, seed=1)
    assert Counter(e.label for e in val) == {"Nothing": 15, "Check White": 10}
    assert sorted(e.line_no for e in train + val) == list(range(100))
    assert [e.line_no for e in train] == sorted(e.line_no for e in train)
    assert split_entries(entries, 0.25, seed=1) == (train, val)
    assert split_entries(entries, 0.25, seed=2)[1] != val
    assert split_entries(entries, 0.0, seed=1) == (entries, [])


def test_incompatible_networks_are_refused(tmp_path: Path) -> None:
    cases = [
        (network_file(tmp_path / "in.nn", inputs=768), "does not match encoder onehot769"),
        (network_file(tmp_path / "out.nn", outputs=3), "does not match the 5 classes of full5"),
        (network_file(tmp_path / "meta.nn", metadata={"encoder": "onehot769"}), "has no 'labels'"),
        (
            network_file(tmp_path / "unk.nn", metadata={"encoder": "planes", "labels": "full5"}),
            "unknown encoder 'planes'",
        ),
    ]
    for path, message in cases:
        with pytest.raises(AnalyzerError, match=message):
            load_network(path)


def test_canonical_pair_is_compatible(tmp_path: Path) -> None:
    meta = {"encoder": "canonical768", "labels": "canonical3"}
    check_compatible(load(network_file(tmp_path / "c.nn", inputs=768, outputs=3, metadata=meta)))


def test_corrupted_file_names_the_loadfile(tmp_path: Path) -> None:
    path = tmp_path / "bad.nn"
    path.write_bytes(b"garbage")
    with pytest.raises(AnalyzerError, match=r"LOADFILE '.*bad\.nn': not a my_torch network"):
        load_network(path)


def test_progress_lines(capsys: pytest.CaptureFixture[str]) -> None:
    show = progress(10)
    show(EpochLog(2, 0.001, 1.25, 0.5, 0.8, 0.4, 0.85, 0.7))
    show(EpochLog(3, 0.001, 1.0, 0.5, 0.8, None, None, None))
    assert capsys.readouterr().out.splitlines() == [
        "epoch 2/10  lr 1.00e-03  loss 0.5000  acc 0.8000  val_loss 0.4000  val_acc 0.8500  1.2s",
        "epoch 3/10  lr 1.00e-03  loss 0.5000  acc 0.8000  1.0s",
    ]


def test_train_on_5000_lines_lowers_the_validation_loss(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    boards = tmp_path / "boards.txt"
    boards.write_text("\n".join(dataset_sample(SAMPLE_LINES)) + "\n")
    loadfile, savefile = network_file(tmp_path / "net.nn"), tmp_path / "trained.nn"
    before = loadfile.read_bytes()
    assert main(["--train", "--save", str(savefile), str(loadfile), str(boards)]) == EXIT_SUCCESS
    out = capsys.readouterr().out
    val_losses = [float(v) for v in re.findall(r"val_loss (\d+\.\d+)", out)]
    assert len(val_losses) == TRAINING["epochs"]
    assert val_losses[-1] < val_losses[0]
    assert loadfile.read_bytes() == before
    trained = load(savefile)
    assert trained.trained["epochs"] == TRAINING["epochs"]
    assert trained.trained["best_val_accuracy"] > 0.4
    assert trained.metadata == load(loadfile).metadata


def test_train_without_save_overwrites_the_loadfile(tmp_path: Path) -> None:
    boards = tmp_path / "boards.txt"
    boards.write_text("\n".join(dataset_sample(SAMPLE_LINES)[:300]) + "\n")
    loadfile = network_file(tmp_path / "net.nn")
    before = load(loadfile).network.get_weights()["0.dense.W"]
    assert main(["--train", str(loadfile), str(boards)]) == EXIT_SUCCESS
    after: LoadedNetwork = load(loadfile)
    assert after.trained["epochs"] == TRAINING["epochs"]
    assert not np.array_equal(after.network.get_weights()["0.dense.W"], before)
    assert main(["--train", str(loadfile), str(boards)]) == EXIT_SUCCESS
    assert load(loadfile).trained["epochs"] == 2 * TRAINING["epochs"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "has no chessboard"),
        ("8/8/8/8/8/8/8/k1K5 w - - 0 1\n", "missing expected output"),
        ("8/8/8/8/8/8/8/k1K5 w - - 0 1 Stalemate\n", "line 1: unknown label 'Stalemate'"),
    ],
)
def test_train_errors_exit_84(
    content: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    boards = tmp_path / "boards.txt"
    boards.write_text(content)
    loadfile = network_file(tmp_path / "net.nn")
    before = loadfile.read_bytes()
    assert main(["--train", str(loadfile), str(boards)]) == EXIT_ERROR
    assert re.search(message, capsys.readouterr().err)
    assert loadfile.read_bytes() == before


def test_incompatible_network_exits_84(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    boards = tmp_path / "boards.txt"
    boards.write_text("8/8/8/8/8/8/8/k1K5 w - - 0 1 Nothing\n")
    loadfile = network_file(tmp_path / "net.nn", inputs=768)
    assert main(["--train", str(loadfile), str(boards)]) == EXIT_ERROR
    assert "does not match encoder" in capsys.readouterr().err


def test_dataset_sample_covers_every_label(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("\n".join(dataset_sample(SAMPLE_LINES)) + "\n")
    labels = Counter(e.label for e in read_chessfile(path, require_label=True))
    assert len(labels) == 5
    assert sum(labels.values()) == SAMPLE_LINES
