import time

import numpy as np
import pytest

from analyzer.encoding import ENCODERS
from analyzer.encoding.canonical import flip
from analyzer.fen import parse_fen

START = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
KINGS_BLACK_TO_MOVE = parse_fen("8/8/8/8/8/8/8/k1K5 b")
SAMPLES = [
    START,
    KINGS_BLACK_TO_MOVE,
    parse_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"),
    parse_fen("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1"),
    parse_fen("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 4 20"),
]
BOARDS_PER_SECOND_TARGET = 100_000
SECONDS_LIMIT = 5.0


def column(piece: str, square: int) -> int:
    return "PNBRQKpnbrqk".index(piece) * 64 + square


def test_encoders_are_discovered_with_their_size() -> None:
    assert ENCODERS.names() == ("canonical768", "onehot769")
    assert ENCODERS.get("onehot769").size == 769
    assert ENCODERS.get("canonical768").size == 768
    for name in ENCODERS.names():
        assert ENCODERS.get(name).kind == name


def test_onehot769_indices_on_the_start_position() -> None:
    (row,) = ENCODERS.get("onehot769")().encode([START])
    assert row.dtype == np.float32
    assert row.sum() == 33
    assert row[column("K", 60)] == row[column("k", 4)] == 1
    assert row[[column("P", square) for square in range(48, 56)]].tolist() == [1] * 8
    assert row[column("r", 0)] == row[column("R", 63)] == 1
    assert row[768] == 1


def test_onehot769_side_bit_and_kings() -> None:
    (row,) = ENCODERS.get("onehot769")().encode([KINGS_BLACK_TO_MOVE])
    assert np.flatnonzero(row).tolist() == [column("K", 58), column("k", 56)]


def test_canonical768_flips_when_black_is_to_move() -> None:
    (row,) = ENCODERS.get("canonical768")().encode([KINGS_BLACK_TO_MOVE])
    assert np.flatnonzero(row).tolist() == [column("K", 0), column("k", 2)]


def test_canonical768_matches_onehot_of_the_side_to_move() -> None:
    canonical = ENCODERS.get("canonical768")()
    onehot = ENCODERS.get("onehot769")()
    for board in SAMPLES:
        white_view = board if board.white_to_move else flip(board)
        np.testing.assert_array_equal(
            canonical.encode([board]), onehot.encode([white_view])[:, :768]
        )
        np.testing.assert_array_equal(canonical.encode([board]), canonical.encode([flip(board)]))


def test_double_flip_is_identity() -> None:
    for board in SAMPLES:
        assert flip(flip(board)) == board


def test_flip_swaps_colors_ranks_and_rights() -> None:
    flipped = flip(SAMPLES[3])
    assert flipped.white_to_move
    assert flipped.en_passant == "d6"
    assert flipped.squares[:16] == tuple("rnbqkbnrppp.pppp")
    assert flip(SAMPLES[4]).castling == "Qk"
    assert flip(KINGS_BLACK_TO_MOVE).castling == "-"


@pytest.mark.parametrize("name", ["onehot769", "canonical768"])
def test_shapes_and_empty_input(name: str) -> None:
    encoder = ENCODERS.get(name)()
    assert encoder.encode(SAMPLES).shape == (len(SAMPLES), encoder.size)
    assert encoder.encode([]).shape == (0, encoder.size)


@pytest.mark.parametrize("name", ["onehot769", "canonical768"])
def test_100k_boards_in_less_than_5_seconds(name: str) -> None:
    boards = SAMPLES * (BOARDS_PER_SECOND_TARGET // len(SAMPLES))
    start = time.perf_counter()
    encoded = ENCODERS.get(name)().encode(boards)
    assert time.perf_counter() - start < SECONDS_LIMIT
    assert len(encoded) == BOARDS_PER_SECOND_TARGET
