import dataclasses

import pytest

from analyzer.fen import Board, FenError, parse_fen

SUBJECT_FENS = [
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1",
    "rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3",
    "8/8/8/8/8/8/8/k1K5 w - - 0 1",
]


@pytest.mark.parametrize("text", SUBJECT_FENS)
def test_subject_fens_parse(text: str) -> None:
    board = parse_fen(text)
    assert len(board.squares) == 64
    assert board.squares.count("K") == board.squares.count("k") == 1


def test_fields_of_a_full_fen() -> None:
    board = parse_fen(SUBJECT_FENS[2])
    assert board.squares[:8] == tuple("rnbqkbnr")
    assert board.squares[35] == "P"
    assert board.squares[51] == "."
    assert not board.white_to_move
    assert (board.castling, board.en_passant, board.halfmove, board.fullmove) == (
        "KQkq",
        "d3",
        0,
        1,
    )


def test_squares_go_from_a8_to_h1() -> None:
    squares = parse_fen("k7/8/8/8/8/8/8/7K w").squares
    assert (squares[0], squares[63]) == ("k", "K")
    assert set(squares[1:63]) == {"."}


def test_optional_fields_take_default_values() -> None:
    board = parse_fen("8/8/8/8/8/8/8/k1K5 b")
    assert (board.castling, board.en_passant, board.halfmove, board.fullmove) == ("-", None, 0, 1)
    assert parse_fen("8/8/8/8/8/8/8/k1K5 b Kq").castling == "Kq"


def test_extra_whitespace_is_accepted() -> None:
    assert parse_fen("  8/8/8/8/8/8/8/k1K5 \t w   -  -  0 1 ") == parse_fen(SUBJECT_FENS[4])


def test_castling_rights_are_normalized() -> None:
    assert parse_fen("r3k2r/8/8/8/8/8/8/R3K2R w qkQK - 0 1").castling == "KQkq"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least the piece placement"),
        ("8/8/8/8/8/8/8/k1K5", "at least the piece placement"),
        ("8/8/8/8/8/8/8/k1K5 x", "side to move must be 'w' or 'b'"),
        ("8/8/8/8/8/8/8/k1K5 w - - 0 1 extra", "at most 6 FEN fields"),
        ("8/8/8/8/8/8/k1K5 w", "expected 8 ranks, got 7"),
        ("8P/8/8/8/8/8/8/k1K5 w", "rank 8 has 9 squares"),
        ("8/8/8/7/8/8/8/k1K5 w", "rank 5 has 7 squares"),
        ("8/8/8/8/8/8/8/k1K4x w", "unknown character"),
        ("......../8/8/8/8/8/8/k1K5 w", "unknown character"),
        ("8/8/8/8/8/8/8/k7 w", "exactly one 'K', got 0"),
        ("k7/8/8/8/8/8/8/k1K5 w", "exactly one 'k', got 2"),
        ("8/8/8/8/8/8/8/k1K5 w KX", "invalid castling rights"),
        ("8/8/8/8/8/8/8/k1K5 w KK", "invalid castling rights"),
        ("8/8/8/8/8/8/8/k1K5 w - e9", "invalid en passant square"),
        ("8/8/8/8/8/8/8/k1K5 w - z3", "invalid en passant square"),
        ("8/8/8/8/8/8/8/k1K5 w - - -1 1", "halfmove clock must be a non-negative integer"),
        ("8/8/8/8/8/8/8/k1K5 w - - 0 x", "fullmove number must be a non-negative integer"),
    ],
)
def test_invalid_fens_are_rejected(text: str, message: str) -> None:
    with pytest.raises(FenError, match=message):
        parse_fen(text)


def test_board_is_immutable() -> None:
    board = parse_fen(SUBJECT_FENS[0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        board.white_to_move = False  # type: ignore[misc]
    assert isinstance(board, Board)
