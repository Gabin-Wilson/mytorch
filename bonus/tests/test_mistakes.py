from pathlib import Path

import numpy as np
import pytest

from analyzer.fen import parse_fen
from bonus.visuals.board import plot_grid
from bonus.visuals.mistakes import Mistake, caption, mc_votes, showcase
from bonus.visuals.settings import SettingsError
from my_torch.network import build_network

DENSE = {"type": "dense", "units": 3}
FEN = "4k3/8/8/8/8/8/8/4K3 w - - 0 1"


def mistake(expected: str, predicted: str, top: float) -> Mistake:
    return Mistake(FEN, expected, predicted, [1 - top, top, 0.0], [0, 7, 3], 2)


def network(layers: list[dict]) -> object:
    spec = {"input": 4, "layers": [{"type": "dense", "units": 6}, *layers, DENSE]}
    return build_network(spec, np.random.default_rng(0), {})


def test_mc_votes_counts_every_pass() -> None:
    features = np.random.default_rng(1).random((5, 4), dtype=np.float32)
    votes = mc_votes(network([{"type": "dropout", "rate": 0.5}]), features, 3, 7, seed=0)
    assert votes.shape == (5, 3)
    assert (votes.sum(axis=1) == 7).all()


def test_mc_votes_needs_dropout() -> None:
    with pytest.raises(SettingsError, match="no dropout"):
        mc_votes(network([]), np.zeros((1, 4), dtype=np.float32), 3, 2, seed=0)


def test_showcase_takes_the_most_frequent_confusions_first() -> None:
    mistakes = [
        mistake("Check White", "Checkmate White", 0.6),
        mistake("Check White", "Checkmate White", 0.9),
        mistake("Check White", "Checkmate White", 0.7),
        mistake("Nothing", "Check White", 0.99),
    ]
    chosen = showcase(mistakes, rows=1, columns=2)
    assert [round(max(m.probabilities), 2) for m in chosen] == [0.9, 0.7]


def test_caption_names_both_labels_and_the_votes() -> None:
    text = caption(mistake("Check White", "Checkmate White", 0.9), passes=10)
    assert "Check White" in text
    assert "Checkmate White" in text
    assert "7/10" in text


def test_plot_grid_writes_a_figure(tmp_path: Path) -> None:
    path = tmp_path / "grid.png"
    plot_grid([(parse_fen(FEN), "caption")] * 3, columns=2, path=path)
    assert path.stat().st_size > 0


def test_plot_grid_needs_a_board(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no mistake"):
        plot_grid([], columns=2, path=tmp_path / "grid.png")
