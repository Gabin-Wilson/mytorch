import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.chessfile import read_chessfile
from analyzer.constants import EMPTY_SQUARE, PIECE_BUCKETS
from analyzer.errors import AnalyzerError
from analyzer.fen import Board
from tools.data.extract import DESTINATION as RAW_DIR
from tools.data.extract import EXIT_ERROR, EXPECTED_SHA256, sha256_of

SPLITS_DIR = Path("data/splits")
MANIFEST = "manifest.json"
SEED = 42
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
# Largest allowed gap, in percentage points, between a stratum share in a split and overall.
TOLERANCE = 0.5


class SplitError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Position:
    line: str
    label: str
    bucket: str


def piece_bucket(board: Board) -> str:
    count = len(board.squares) - board.squares.count(EMPTY_SQUARE)
    return next(name for limit, name in PIECE_BUCKETS if count <= limit)


def position_key(board: Board) -> tuple[str, bool, str, str | None]:
    return "".join(board.squares), board.white_to_move, board.castling, board.en_passant


def load_positions(raw_dir: Path, names: Sequence[str]) -> tuple[list[Position], int]:
    labels: dict[tuple[str, bool, str, str | None], str] = {}
    positions: list[Position] = []
    lines = 0
    for name in names:
        path = raw_dir / name
        with path.open(encoding="utf-8") as handle:
            texts = handle.readlines()
        for entry in read_chessfile(path, require_label=True):
            lines += 1
            key, label = position_key(entry.board), str(entry.label)
            if key in labels:
                if labels[key] != label:
                    raise SplitError(
                        f"{path}: line {entry.line_no}: same position labeled {label}"
                        f" and {labels[key]}"
                    )
                continue
            labels[key] = label
            line = " ".join(texts[entry.line_no - 1].split())
            positions.append(Position(line, label, piece_bucket(entry.board)))
    return positions, lines


def assign(
    positions: Sequence[Position], ratios: Mapping[str, float], rng: np.random.Generator
) -> dict[str, list[Position]]:
    strata: dict[tuple[str, str], list[Position]] = defaultdict(list)
    for position in positions:
        strata[(position.label, position.bucket)].append(position)
    splits: dict[str, list[Position]] = {name: [] for name in ratios}
    for stratum in sorted(strata):
        members = strata[stratum]
        order = rng.permutation(len(members))
        stops = np.round(np.cumsum(list(ratios.values())) * len(members)).astype(int)
        stops[-1] = len(members)
        for name, start, stop in zip(splits, [0, *stops[:-1]], stops, strict=True):
            splits[name].extend(members[i] for i in order[start:stop])
    return {
        name: [chosen[i] for i in rng.permutation(len(chosen))] for name, chosen in splits.items()
    }


def stratum_gap(splits: Mapping[str, Sequence[Position]]) -> float:
    everything = [position for chosen in splits.values() for position in chosen]
    overall = _shares(everything)
    return max(
        abs(_shares(chosen).get(stratum, 0.0) - share)
        for chosen in splits.values()
        for stratum, share in overall.items()
    )


def _shares(positions: Sequence[Position]) -> dict[tuple[str, str], float]:
    counts = Counter((position.label, position.bucket) for position in positions)
    return {stratum: 100 * count / len(positions) for stratum, count in counts.items()}


def split_dataset(
    raw_dir: Path,
    destination: Path,
    names: Sequence[str] = tuple(EXPECTED_SHA256),
    seed: int = SEED,
    ratios: Mapping[str, float] = RATIOS,
) -> dict[str, Any]:
    positions, lines = load_positions(raw_dir, names)
    splits = assign(positions, ratios, np.random.default_rng(seed))
    gap = stratum_gap(splits)
    if gap > TOLERANCE:
        raise SplitError(f"stratification gap {gap:.3f} points exceeds {TOLERANCE}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".split-", dir=destination.parent))
    try:
        summaries = {name: _write(staging, name, chosen) for name, chosen in splits.items()}
        manifest = {
            "seed": seed,
            "ratios": dict(ratios),
            "source": {
                "lines": lines,
                "unique": len(positions),
                "duplicates": lines - len(positions),
                "files": {name: sha256_of(raw_dir / name) for name in names},
            },
            "fingerprint": _fingerprint(summaries),
            "max_stratum_gap_points": round(gap, 4),
            "splits": summaries,
        }
        (staging / MANIFEST).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        shutil.rmtree(destination, ignore_errors=True)
        staging.rename(destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return manifest


def _write(directory: Path, name: str, positions: Sequence[Position]) -> dict[str, Any]:
    path = directory / f"{name}.txt"
    # LF on every platform, so that the sha256 of the split does not depend on the system.
    text = "".join(f"{position.line}\n" for position in positions)
    path.write_text(text, encoding="utf-8", newline="\n")
    return {
        "file": path.name,
        "lines": len(positions),
        "sha256": sha256_of(path),
        "labels": dict(sorted(Counter(position.label for position in positions).items())),
        "buckets": dict(sorted(Counter(position.bucket for position in positions).items())),
    }


def _fingerprint(summaries: Mapping[str, Mapping[str, Any]]) -> str:
    hashes = {name: summary["sha256"] for name, summary in summaries.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deduplicate the dataset and write the frozen split."
    )
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--dest", type=Path, default=SPLITS_DIR)
    args = parser.parse_args(argv)
    try:
        manifest = split_dataset(args.raw, args.dest)
    except (AnalyzerError, SplitError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    sizes = ", ".join(f"{name} {summary['lines']}" for name, summary in manifest["splits"].items())
    print(f"{manifest['source']['unique']} unique positions ({sizes}) written to {args.dest}")
    print(f"fingerprint {manifest['fingerprint']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
