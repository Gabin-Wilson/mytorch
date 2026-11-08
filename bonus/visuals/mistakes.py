"""Validation positions the delivered network gets wrong, with how sure it was of each answer."""

import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.chessfile import Entry, read_chessfile
from analyzer.constants import BOARD_SQUARES, EMPTY_SQUARE
from analyzer.data import prepare_eval_data
from analyzer.fen import parse_fen
from analyzer.labels import LABEL_SCHEMES
from analyzer.training import load_network
from bonus.visuals.board import plot_grid
from bonus.visuals.parity import split_line
from bonus.visuals.settings import SettingsError, require, run
from my_torch.network import Network, Stochastic
from my_torch.serialization import LoadedNetwork

DATA_NAME = "mistakes.json"
FIGURE_NAME = "mistakes.png"


@dataclass(frozen=True)
class Mistake:
    fen: str
    expected: str
    predicted: str
    probabilities: list[float]
    votes: list[int]
    pieces: int


def mc_votes(
    network: Network, features: np.ndarray, classes: int, passes: int, seed: int
) -> np.ndarray:
    """Count, for each position, how many dropout passes pick each class."""
    stochastic = [layer for layer in network.layers if isinstance(layer, Stochastic)]
    if not stochastic:
        raise SettingsError("the network has no dropout layer, there is nothing to sample")
    rng = np.random.default_rng(seed)
    votes = np.zeros((len(features), classes), dtype=np.int64)
    rows = np.arange(len(features))
    try:
        for layer in stochastic:
            layer.set_mc(rng)
        for _ in range(passes):
            votes[rows, network.predict(features)] += 1
    finally:
        for layer in stochastic:
            layer.set_mc(None)
    return votes


def find_mistakes(
    loaded: LoadedNetwork, entries: Sequence[Entry], fens: Sequence[str], passes: int, seed: int
) -> list[Mistake]:
    features, _ = prepare_eval_data(entries, loaded.metadata)
    probabilities = loaded.network.predict_proba(features)
    scheme = LABEL_SCHEMES.get(loaded.metadata["labels"])()
    predicted = [
        scheme.to_label(int(index), entry.board)
        for index, entry in zip(probabilities.argmax(axis=1), entries, strict=True)
    ]
    wrong = [i for i, entry in enumerate(entries) if entry.label != predicted[i]]
    classes = probabilities.shape[1]
    votes = mc_votes(loaded.network, features[wrong], classes, passes, seed) if wrong else []
    mistakes = [
        Mistake(
            fen=fens[i],
            expected=str(entries[i].label),
            predicted=predicted[i],
            probabilities=[round(float(p), 4) for p in probabilities[i]],
            votes=[int(v) for v in vote],
            pieces=BOARD_SQUARES - entries[i].board.squares.count(EMPTY_SQUARE),
        )
        for i, vote in zip(wrong, votes, strict=True)
    ]
    return sorted(mistakes, key=lambda m: (m.expected, m.predicted, -max(m.probabilities)))


def showcase(mistakes: Sequence[Mistake], rows: int, columns: int) -> list[Mistake]:
    """The most confident mistakes of the most frequent confusions, one confusion per row."""
    pairs = Counter((m.expected, m.predicted) for m in mistakes)
    chosen = []
    for pair, _ in pairs.most_common(rows):
        same = [m for m in mistakes if (m.expected, m.predicted) == pair]
        chosen.extend(sorted(same, key=lambda m: -max(m.probabilities))[:columns])
    return chosen


def caption(mistake: Mistake, passes: int) -> str:
    sure = round(100 * max(mistake.probabilities))
    kept = mistake.votes[mistake.probabilities.index(max(mistake.probabilities))]
    return (
        f"attendu : {mistake.expected}\nprédit : {mistake.predicted}\n"
        f"sûr à {sure} %, {kept}/{passes} passes"
    )


def build(settings: dict[str, Any]) -> None:
    paths, options = settings["paths"], settings["mistakes"]
    validation = Path(require(paths, "validation", str, "paths"))
    passes = require(options, "mc_passes", int, "mistakes")
    if passes <= 0:
        raise SettingsError(f"mistakes.mc_passes must be positive, got {passes}")
    entries = read_chessfile(validation, require_label=True)
    lines = [line for line in validation.read_text(encoding="utf-8").splitlines() if line.strip()]
    fens = [split_line(line)[0] for line in lines]
    loaded = load_network(Path(require(paths, "network", str, "paths")))
    seed = require(options, "seed", int, "mistakes")
    mistakes = find_mistakes(loaded, entries, fens, passes, seed)
    data_dir = Path(require(paths, "web_data", str, "paths"))
    data_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "network": require(paths, "network", str, "paths"),
        "trained": dict(loaded.trained),
        "positions": len(entries),
        "passes": passes,
        "mistakes": [asdict(m) for m in mistakes],
    }
    (data_dir / DATA_NAME).write_text(json.dumps(payload), encoding="utf-8")
    rows = require(options, "grid_rows", int, "mistakes")
    columns = require(options, "grid_columns", int, "mistakes")
    boards = [(parse_fen(m.fen), caption(m, passes)) for m in showcase(mistakes, rows, columns)]
    plot_grid(boards, columns, Path(require(paths, "figures", str, "paths")) / FIGURE_NAME)
    print(f"{len(mistakes)} mistakes on {len(entries)} validation positions")


def main() -> int:
    return run(build)


if __name__ == "__main__":
    sys.exit(main())
