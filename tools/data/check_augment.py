import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

from analyzer.augment import TRANSFORMS
from analyzer.chessfile import read_chessfile
from analyzer.constants import BOARD_SIZE, BOARD_SQUARES, EMPTY_SQUARE, NO_VALUE
from analyzer.errors import AnalyzerError
from analyzer.fen import Board
from tools.data.analyze import engine_label
from tools.data.extract import DESTINATION as RAW_DIR
from tools.data.extract import EXIT_ERROR, EXPECTED_SHA256

MISMATCH = "label_changed"


def board_fen(board: Board) -> str:
    ranks = []
    for start in range(0, BOARD_SQUARES, BOARD_SIZE):
        text, empty = "", 0
        for square in board.squares[start : start + BOARD_SIZE]:
            if square == EMPTY_SQUARE:
                empty += 1
                continue
            text += (str(empty) if empty else "") + square
            empty = 0
        ranks.append(text + (str(empty) if empty else ""))
    side = "w" if board.white_to_move else "b"
    passant = board.en_passant or NO_VALUE
    return f"{'/'.join(ranks)} {side} {board.castling} {passant} {board.halfmove} {board.fullmove}"


def check_file(path: Path) -> dict[str, Counter[str]]:
    # The rules engine recomputes the state of each transformed board and compares it with the
    # label the transform predicts.
    counts: dict[str, Counter[str]] = {name: Counter() for name in TRANSFORMS}
    for entry in read_chessfile(path, require_label=True):
        for name, function in TRANSFORMS.items():
            moved = function(entry)
            counts[name]["boards"] += 1
            if engine_label(chess.Board(board_fen(moved.board))) != moved.label:
                counts[name][MISMATCH] += 1
    return counts


def check(raw_dir: Path, workers: int) -> dict[str, dict[str, int]]:
    paths = [raw_dir / name for name in EXPECTED_SHA256]
    totals: dict[str, Counter[str]] = {name: Counter() for name in TRANSFORMS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for counts in pool.map(check_file, paths):
            for name, counter in counts.items():
                totals[name].update(counter)
    return {name: {"boards": c["boards"], MISMATCH: c[MISMATCH]} for name, c in totals.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check every augmentation against chess rules.")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, help="JSON file that receives the counts")
    args = parser.parse_args(argv)
    try:
        result = check(args.raw, args.workers)
    except (AnalyzerError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    for name, counts in result.items():
        print(f"{name}: {counts['boards']} boards, {counts[MISMATCH]} label(s) changed")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return EXIT_ERROR if any(counts[MISMATCH] for counts in result.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
