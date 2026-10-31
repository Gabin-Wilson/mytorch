from dataclasses import dataclass
from pathlib import Path

from analyzer.constants import LABEL_HEADS
from analyzer.fen import Board, FenError, parse_fen


@dataclass(frozen=True, slots=True)
class Entry:
    board: Board
    label: str | None
    line_no: int


def read_chessfile(path: str | Path, require_label: bool) -> list[Entry]:
    entries: list[Entry] = []
    try:
        with Path(path).open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                entry = _parse_line(line, line_no, require_label)
                if entry is not None:
                    entries.append(entry)
    except FenError as error:
        raise FenError(f"{path}: {error}") from None
    except UnicodeDecodeError:
        raise FenError(f"{path}: not a UTF-8 text file") from None
    return entries


def _parse_line(line: str, line_no: int, require_label: bool) -> Entry | None:
    tokens = line.split()
    if not tokens:
        return None
    cut = next((i for i, token in enumerate(tokens) if token in LABEL_HEADS), len(tokens))
    label = " ".join(tokens[cut:]) or None
    if label is None and require_label:
        raise FenError(f"line {line_no}: missing expected output after the FEN")
    try:
        board = parse_fen(" ".join(tokens[:cut]))
    except FenError as error:
        raise FenError(f"line {line_no}: {error}") from None
    return Entry(board, label, line_no)
