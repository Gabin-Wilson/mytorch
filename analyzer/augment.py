from collections.abc import Callable, Sequence
from dataclasses import replace

from analyzer.chessfile import Entry
from analyzer.constants import BLACK, BOARD_SIZE, BOARD_SQUARES, FILES, NO_VALUE, WHITE
from analyzer.encoding.canonical import flip
from analyzer.errors import AnalyzerError

type Transform = Callable[[Entry], Entry]

TRANSFORMS: dict[str, Transform] = {}


def transform(name: str) -> Callable[[Transform], Transform]:
    def decorator(function: Transform) -> Transform:
        if name in TRANSFORMS:
            raise ValueError(f"augmentation '{name}' is already registered")
        TRANSFORMS[name] = function
        return function

    return decorator


def augment(entries: Sequence[Entry], kinds: Sequence[str]) -> list[Entry]:
    # Each kind adds the transformed copy of everything before it: two kinds give 4 boards.
    result = list(entries)
    for kind in kinds:
        if kind not in TRANSFORMS:
            raise AnalyzerError(f"unknown augmentation '{kind}'")
        result += [TRANSFORMS[kind](entry) for entry in result]
    return result


@transform("mirror")
def mirror(entry: Entry) -> Entry:
    # Files a and h swap. The rules of check do not depend on the file, but castling does,
    # so the mirrored board loses its castling rights.
    board = entry.board
    ranks = [board.squares[i : i + BOARD_SIZE] for i in range(0, BOARD_SQUARES, BOARD_SIZE)]
    mirrored = replace(
        board,
        squares=tuple(square for rank in ranks for square in reversed(rank)),
        castling=NO_VALUE,
        en_passant=_mirror_square(board.en_passant),
    )
    return replace(entry, board=mirrored)


@transform("color_swap")
def color_swap(entry: Entry) -> Entry:
    # Ranks reversed and colors swapped: the side in check changes color, so does the label.
    return replace(entry, board=flip(entry.board), label=_swap_color(entry.label))


def _mirror_square(square: str | None) -> str | None:
    if square is None:
        return None
    return FILES[len(FILES) - 1 - FILES.index(square[0])] + square[1]


def _swap_color(label: str | None) -> str | None:
    if label is None:
        return None
    state, _, color = label.partition(" ")
    swapped = {WHITE: BLACK, BLACK: WHITE}.get(color)
    return label if swapped is None else f"{state} {swapped}"
