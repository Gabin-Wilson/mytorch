from collections.abc import Sequence

import numpy as np

from analyzer.constants import BOARD_SIZE, BOARD_SQUARES, CASTLING_RIGHTS, NO_VALUE, PIECES, RANKS
from analyzer.encoding.base import ENCODERS, PLANES, Encoder, one_hot, side_to_move, square_codes
from analyzer.fen import Board

# Code of each piece once its color is swapped (0 stays an empty square).
_SWAPPED = np.array([0, *(PIECES.index(piece.swapcase()) + 1 for piece in PIECES)], np.uint8)


def flip(board: Board) -> Board:
    ranks = [board.squares[i : i + BOARD_SIZE] for i in range(0, BOARD_SQUARES, BOARD_SIZE)]
    return Board(
        squares=tuple(square.swapcase() for rank in reversed(ranks) for square in rank),
        white_to_move=not board.white_to_move,
        castling=_flip_castling(board.castling),
        en_passant=_flip_square(board.en_passant),
        halfmove=board.halfmove,
        fullmove=board.fullmove,
    )


def _flip_castling(castling: str) -> str:
    if castling == NO_VALUE:
        return NO_VALUE
    swapped = castling.swapcase()
    return "".join(right for right in CASTLING_RIGHTS if right in swapped)


def _flip_square(square: str | None) -> str | None:
    if square is None:
        return None
    return square[0] + RANKS[len(RANKS) - 1 - RANKS.index(square[1])]


@ENCODERS.register("canonical768")
class Canonical768(Encoder):
    kind = "canonical768"
    size = PLANES * BOARD_SQUARES

    def encode(self, boards: Sequence[Board]) -> np.ndarray:
        codes = square_codes(boards)
        black = ~side_to_move(boards)
        mirrored = codes[black].reshape(-1, BOARD_SIZE, BOARD_SIZE)[:, ::-1, :]
        codes[black] = _SWAPPED[mirrored].reshape(-1, BOARD_SQUARES)
        return one_hot(codes, extra_columns=0)
