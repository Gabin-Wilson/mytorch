import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_training import dataset_sample

from analyzer.chessfile import read_chessfile
from analyzer.constants import EXIT_ERROR, EXIT_SUCCESS
from analyzer.errors import AnalyzerError
from analyzer.main import main
from analyzer.predict import predict_labels
from my_torch.network import Network, build_network
from my_torch.serialization import LoadedNetwork, load, save
from my_torch.trainer import TrainConfig

TRAINING = TrainConfig.from_dict(
    {"epochs": 1, "batch_size": 8, "seed": 4, "optimizer": {"type": "adam", "lr": 0.001}}
)
FULL5 = {"Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black"}
# White to move -> first board, black to move -> second, as in the subject example.
BOARDS = [
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1",
    "rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3",
    "8/8/8/8/8/8/8/k1K5 w - - 0 1",
]
PREDICTION_LINES = 100_000
SECONDS_LIMIT = 10.0


def side_network(encoder: str = "onehot769", labels: str = "full5", outputs: int = 5) -> Network:
    inputs = 769 if encoder == "onehot769" else 768
    spec = {"input": inputs, "layers": [{"type": "dense", "units": outputs, "init": "zeros"}]}
    network = build_network(spec, np.random.default_rng(0), {"encoder": encoder, "labels": labels})
    # Class 1 wins when white is to move (bit 768 set), class 0 otherwise.
    network.layers[0].params["b"][0] = 5.0
    if inputs == 769:
        network.layers[0].params["W"][768, 1] = 10.0
    return network


def loaded(network: Network, **metadata: Any) -> LoadedNetwork:
    network.metadata.update(metadata)
    return LoadedNetwork(network, TRAINING, network.metadata)


def boards_file(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "boards.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_one_label_per_board_in_order(tmp_path: Path) -> None:
    entries = read_chessfile(boards_file(tmp_path, BOARDS), require_label=False)
    labels = predict_labels(loaded(side_network()), entries)
    assert labels == ["Check White", "Check White", "Nothing", "Nothing", "Check White"]


def test_expected_labels_are_ignored(tmp_path: Path) -> None:
    lines = [f"{BOARDS[0]} Stalemate", f"{BOARDS[2]} Checkmate White", BOARDS[4]]
    entries = read_chessfile(boards_file(tmp_path, lines), require_label=False)
    assert predict_labels(loaded(side_network()), entries) == [
        "Check White",
        "Nothing",
        "Check White",
    ]


def test_canonical_scheme_gives_full_labels(tmp_path: Path) -> None:
    network = side_network("canonical768", "canonical3", outputs=3)
    network.layers[0].params["b"][:] = [0.0, 1.0, 0.0]
    entries = read_chessfile(boards_file(tmp_path, BOARDS[1:3]), require_label=False)
    assert predict_labels(loaded(network), entries) == ["Check Black", "Check White"]


def test_mc_samples_are_used_and_reproducible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = {
        "input": 769,
        "layers": [
            {"type": "dense", "units": 16, "activation": "relu"},
            {"type": "dropout", "rate": 0.5},
            {"type": "dense", "units": 5},
        ],
    }
    network = build_network(
        spec, np.random.default_rng(1), {"encoder": "onehot769", "labels": "full5"}
    )
    calls: list[int] = []
    original = Network.predict_mc

    def spy(self: Network, x: np.ndarray, samples: int, rng: np.random.Generator) -> Any:
        calls.append(samples)
        return original(self, x, samples, rng)

    monkeypatch.setattr(Network, "predict_mc", spy)
    entries = read_chessfile(boards_file(tmp_path, BOARDS), require_label=False)
    first = predict_labels(loaded(network, mc_samples=7), entries)
    assert first == predict_labels(loaded(network, mc_samples=7), entries)
    assert calls == [7, 7]
    assert set(first) <= FULL5
    predict_labels(loaded(network, mc_samples=0), entries)
    assert calls == [7, 7]


@pytest.mark.parametrize("samples", [-1, 2.5, True, "3"])
def test_invalid_mc_samples(samples: Any, tmp_path: Path) -> None:
    entries = read_chessfile(boards_file(tmp_path, BOARDS), require_label=False)
    with pytest.raises(AnalyzerError, match=r"metadata.mc_samples"):
        predict_labels(loaded(side_network(), mc_samples=samples), entries)


def test_main_prints_only_the_predictions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    network = tmp_path / "net.nn"
    save(network, side_network(), TRAINING)
    boards = boards_file(tmp_path, [f"{BOARDS[0]} Nothing", "", *BOARDS[1:]])
    assert main(["--predict", str(network), str(boards)]) == EXIT_SUCCESS
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        "Check White",
        "Check White",
        "Nothing",
        "Nothing",
        "Check White",
    ]
    assert captured.err == ""
    empty = boards_file(tmp_path, [])
    assert main([str(network), str(empty)]) == EXIT_SUCCESS
    assert capsys.readouterr().out == ""


def test_invalid_line_prints_nothing_and_exits_84(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    network = tmp_path / "net.nn"
    save(network, side_network(), TRAINING)
    boards = boards_file(tmp_path, [BOARDS[0], "8/8/8 w"])
    assert main(["--predict", str(network), str(boards)]) == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "line 2" in captured.err


def test_100000_lines_in_less_than_10_seconds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = {
        "input": 769,
        "layers": [
            {"type": "dense", "units": 512, "activation": "relu"},
            {"type": "dropout", "rate": 0.2},
            {"type": "dense", "units": 256, "activation": "relu"},
            {"type": "dense", "units": 5},
        ],
    }
    network = tmp_path / "net.nn"
    meta = {"encoder": "onehot769", "labels": "full5"}
    save(network, build_network(spec, np.random.default_rng(0), meta), TRAINING)
    boards = boards_file(tmp_path, list(dataset_sample(PREDICTION_LINES)))
    start = time.perf_counter()
    assert main(["--predict", str(network), str(boards)]) == EXIT_SUCCESS
    elapsed = time.perf_counter() - start
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == PREDICTION_LINES
    assert set(lines) <= FULL5
    assert elapsed < SECONDS_LIMIT
    assert load(network).metadata == meta
