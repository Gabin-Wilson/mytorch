import functools
import tempfile
from pathlib import Path

import pytest

from analyzer.chessfile import Entry, read_chessfile
from analyzer.fen import FenError, parse_fen
from tools.data.extract import ARCHIVE, EXPECTED_SHA256, extract

ROOT = Path(__file__).resolve().parents[2]
DATASET_LINES = 723_019
MATE = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "boards.txt"
    path.write_text(text)
    return path


def test_labels_are_optional(tmp_path: Path) -> None:
    path = write(tmp_path, f"{MATE} Checkmate Black\n{START}\n{START}   Nothing\n")
    assert read_chessfile(path, require_label=False) == [
        Entry(parse_fen(MATE), "Checkmate Black", 1),
        Entry(parse_fen(START), None, 2),
        Entry(parse_fen(START), "Nothing", 3),
    ]


def test_label_after_a_short_fen(tmp_path: Path) -> None:
    (entry,) = read_chessfile(write(tmp_path, "8/8/8/8/8/8/8/k1K5 b Check White\n"), True)
    assert entry.label == "Check White"
    assert entry.board == parse_fen("8/8/8/8/8/8/8/k1K5 b")


def test_blank_lines_are_skipped_and_line_numbers_kept(tmp_path: Path) -> None:
    entries = read_chessfile(write(tmp_path, f"\n{START}\n   \n{MATE}"), require_label=False)
    assert [entry.line_no for entry in entries] == [2, 4]


def test_empty_file(tmp_path: Path) -> None:
    assert read_chessfile(write(tmp_path, ""), require_label=True) == []


def test_missing_label_is_rejected_when_required(tmp_path: Path) -> None:
    path = write(tmp_path, f"{START} Nothing\n{START}\n")
    with pytest.raises(FenError, match=r"boards\.txt: line 2: missing expected output"):
        read_chessfile(path, require_label=True)


def test_invalid_line_reports_its_number(tmp_path: Path) -> None:
    path = write(tmp_path, f"{START}\n\n8/8/8/8/8/8/8/k7 w Nothing\n")
    with pytest.raises(FenError, match=r"line 3: expected exactly one 'K'"):
        read_chessfile(path, require_label=False)


def test_binary_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "boards.txt"
    path.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(FenError, match="not a UTF-8 text file"):
        read_chessfile(path, require_label=False)


def test_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        read_chessfile(tmp_path / "absent.txt", require_label=False)


@functools.cache
def dataset_entries() -> tuple[Entry, ...]:
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        extract(ROOT / ARCHIVE, raw)
        return tuple(
            entry for name in EXPECTED_SHA256 for entry in read_chessfile(raw / name, True)
        )


def test_whole_dataset_is_read() -> None:
    entries = dataset_entries()
    assert len(entries) == DATASET_LINES
    assert all(entry.label for entry in entries)
