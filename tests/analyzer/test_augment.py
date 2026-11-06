import chess
import numpy as np
import pytest
from test_chessfile import dataset_entries

from analyzer.augment import TRANSFORMS, augment, color_swap, mirror
from analyzer.chessfile import Entry
from analyzer.encoding import ENCODERS
from analyzer.errors import AnalyzerError
from analyzer.fen import parse_fen
from analyzer.labels import LABEL_SCHEMES
from tools.data.analyze import engine_label
from tools.data.check_augment import board_fen

ENTRIES = [
    Entry(parse_fen("4k3/8/8/3pP3/8/8/8/R3K2R w KQ d6 0 1"), "Nothing", 3),
    Entry(parse_fen("4k3/8/8/8/8/8/4q3/4K3 w - - 4 9"), "Check Black", 7),
]
# One board out of 500 of the provided dataset, about 1 450 boards of every label.
SAMPLE_STEP = 500


def test_transforms_are_registered() -> None:
    assert tuple(TRANSFORMS) == ("mirror", "color_swap")


def test_mirror_swaps_the_files() -> None:
    moved = mirror(ENTRIES[0])
    assert board_fen(moved.board) == "3k4/8/8/3Pp3/8/8/8/R2K3R w - e6 0 1"
    assert (moved.label, moved.line_no) == ("Nothing", 3)


def test_color_swap_flips_the_board_and_the_label() -> None:
    moved = color_swap(ENTRIES[1])
    assert board_fen(moved.board) == "4k3/4Q3/8/8/8/8/8/4K3 b - - 4 9"
    assert (moved.label, moved.line_no) == ("Check White", 7)
    assert color_swap(ENTRIES[0]).label == "Nothing"
    assert color_swap(Entry(ENTRIES[0].board, None, 1)).label is None


def test_augment_keeps_the_originals_first_and_combines_kinds() -> None:
    both = augment(ENTRIES, ["mirror", "color_swap"])
    assert len(both) == 4 * len(ENTRIES)
    assert both[:2] == ENTRIES
    assert both[2:4] == [mirror(entry) for entry in ENTRIES]
    assert both[4:] == [color_swap(entry) for entry in both[:4]]
    assert augment(ENTRIES, []) == ENTRIES
    with pytest.raises(AnalyzerError, match="unknown augmentation 'rotate'"):
        augment(ENTRIES, ["rotate"])


def test_board_fen_reads_back() -> None:
    for entry in dataset_entries()[::SAMPLE_STEP]:
        assert parse_fen(board_fen(entry.board)) == entry.board


def test_labels_follow_the_rules_on_a_sample() -> None:
    for entry in dataset_entries()[::SAMPLE_STEP]:
        for function in TRANSFORMS.values():
            moved = function(entry)
            assert engine_label(chess.Board(board_fen(moved.board))) == moved.label


def test_color_swap_is_a_copy_for_the_canonical_view() -> None:
    # canonical768 already shows every board from the side to move.
    sample = dataset_entries()[::SAMPLE_STEP]
    swapped = [color_swap(entry) for entry in sample]
    encoder = ENCODERS.get("canonical768")()
    np.testing.assert_array_equal(
        encoder.encode([entry.board for entry in sample]),
        encoder.encode([entry.board for entry in swapped]),
    )
    scheme = LABEL_SCHEMES.get("canonical3")()
    assert [scheme.to_index(str(e.label), e.board) for e in sample] == [
        scheme.to_index(str(e.label), e.board) for e in swapped
    ]
