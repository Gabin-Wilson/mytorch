"""Reference answers of the delivered network, used by the browser parity test."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.chessfile import read_chessfile
from analyzer.constants import LABEL_HEADS
from analyzer.data import prepare_eval_data
from analyzer.training import load_network
from bonus.visuals.settings import SettingsError, require, run


def sample_lines(path: Path, count: int, seed: int) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if count > len(lines):
        raise SettingsError(f"parity.positions is {count}, {path} has {len(lines)} positions")
    rng = np.random.default_rng(seed)
    return [lines[index] for index in sorted(rng.choice(len(lines), count, replace=False))]


def split_line(line: str) -> tuple[str, str]:
    tokens = line.split()
    cut = next((i for i, token in enumerate(tokens) if token in LABEL_HEADS), len(tokens))
    return " ".join(tokens[:cut]), " ".join(tokens[cut:])


def analyzer_labels(analyzer: str, network: Path, fens: list[str]) -> list[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as chessfile:
        chessfile.write("\n".join(fens) + "\n")
        chessfile.flush()
        result = subprocess.run(
            [analyzer, "--predict", str(network), chessfile.name],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise SettingsError(f"{analyzer} failed: {result.stderr.strip()}")
    labels = result.stdout.splitlines()
    if len(labels) != len(fens):
        raise SettingsError(f"{analyzer} wrote {len(labels)} labels for {len(fens)} positions")
    return labels


def reference(settings: dict[str, Any], output: Path) -> None:
    paths, parity = settings["paths"], settings["parity"]
    network = Path(require(paths, "network", str, "paths"))
    lines = sample_lines(
        Path(require(paths, "validation", str, "paths")),
        require(parity, "positions", int, "parity"),
        require(parity, "seed", int, "parity"),
    )
    with tempfile.TemporaryDirectory() as folder:
        chessfile = Path(folder) / "positions.txt"
        chessfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
        entries = read_chessfile(chessfile, require_label=True)
    loaded = load_network(network)
    features, _ = prepare_eval_data(entries, loaded.metadata)
    probabilities = loaded.network.predict_proba(features)
    fens = [split_line(line)[0] for line in lines]
    labels = analyzer_labels(require(parity, "analyzer", str, "parity"), network, fens)
    positions = [
        {"fen": fen, "probabilities": [float(p) for p in row], "label": label}
        for fen, row, label in zip(fens, probabilities, labels, strict=True)
    ]
    output.write_text(json.dumps({"network": str(network), "positions": positions}), "utf-8")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON file to write")
    args = parser.parse_args(argv)
    return run(lambda settings: reference(settings, args.output))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
