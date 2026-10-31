from dataclasses import dataclass

from analyzer.constants import (
    BOARD_SIZE,
    CASTLING_RIGHTS,
    DEFAULT_FULLMOVE,
    DEFAULT_HALFMOVE,
    EMPTY_SQUARE,
    FILES,
    KINGS,
    NO_VALUE,
    PIECES,
    RANKS,
    SIDES,
)
from analyzer.errors import AnalyzerError

MAX_FIELDS = 6
_EXPAND = str.maketrans({str(n): EMPTY_SQUARE * n for n in range(1, BOARD_SIZE + 1)})
_PLACEMENT_CHARS = frozenset(PIECES + RANKS + "/")
_DEFAULT_FIELDS = (NO_VALUE, NO_VALUE, str(DEFAULT_HALFMOVE), str(DEFAULT_FULLMOVE))


class FenError(AnalyzerError):
    pass


@dataclass(frozen=True, slots=True)
class Board:
    squares: tuple[str, ...]
    white_to_move: bool
    castling: str
    en_passant: str | None
    halfmove: int
    fullmove: int


def parse_fen(text: str) -> Board:
    fields = text.split()
    if len(fields) < 2:
        raise FenError("expected at least the piece placement and the side to move")
    if len(fields) > MAX_FIELDS:
        raise FenError(f"expected at most {MAX_FIELDS} FEN fields, got {len(fields)}")
    castling, en_passant, halfmove, fullmove = (*fields[2:], *_DEFAULT_FIELDS[len(fields) - 2 :])
    return Board(
        squares=_parse_placement(fields[0]),
        white_to_move=_parse_side(fields[1]),
        castling=_parse_castling(castling),
        en_passant=_parse_en_passant(en_passant),
        halfmove=_parse_counter(halfmove, "halfmove clock"),
        fullmove=_parse_counter(fullmove, "fullmove number"),
    )


def _parse_placement(field: str) -> tuple[str, ...]:
    unknown = set(field) - _PLACEMENT_CHARS
    if unknown:
        raise FenError(f"unknown character(s) {''.join(sorted(unknown))!r} in piece placement")
    ranks = field.split("/")
    if len(ranks) != BOARD_SIZE:
        raise FenError(f"expected {BOARD_SIZE} ranks, got {len(ranks)}")
    expanded = [rank.translate(_EXPAND) for rank in ranks]
    for index, rank in enumerate(expanded):
        if len(rank) != BOARD_SIZE:
            raise FenError(f"rank {BOARD_SIZE - index} has {len(rank)} squares")
    squares = "".join(expanded)
    for king in KINGS:
        if squares.count(king) != 1:
            raise FenError(f"expected exactly one '{king}', got {squares.count(king)}")
    return tuple(squares)


def _parse_side(field: str) -> bool:
    if field not in SIDES:
        raise FenError(f"side to move must be 'w' or 'b', got {field!r}")
    return SIDES[field]


def _parse_castling(field: str) -> str:
    if field == NO_VALUE:
        return NO_VALUE
    if not set(field) <= set(CASTLING_RIGHTS) or len(set(field)) != len(field):
        raise FenError(f"invalid castling rights {field!r}")
    return "".join(right for right in CASTLING_RIGHTS if right in field)


def _parse_en_passant(field: str) -> str | None:
    if field == NO_VALUE:
        return None
    if len(field) != 2 or field[0] not in FILES or field[1] not in RANKS:
        raise FenError(f"invalid en passant square {field!r}")
    return field


def _parse_counter(field: str, name: str) -> int:
    if not (field.isascii() and field.isdigit()):
        raise FenError(f"{name} must be a non-negative integer, got {field!r}")
    return int(field)
