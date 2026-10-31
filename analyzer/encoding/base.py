from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import numpy as np

from analyzer.constants import BOARD_SQUARES, PIECES
from analyzer.fen import Board
from my_torch.registry import Registry

PLANES = len(PIECES)
# Byte value of a square character -> 0 for an empty square, 1 + index in PIECES otherwise.
_CODES = np.zeros(256, dtype=np.uint8)
_CODES[[ord(piece) for piece in PIECES]] = np.arange(1, PLANES + 1)


class Encoder(ABC):
    kind: ClassVar[str]
    size: ClassVar[int]

    @abstractmethod
    def encode(self, boards: Sequence[Board]) -> np.ndarray: ...


def square_codes(boards: Sequence[Board]) -> np.ndarray:
    raw = "".join(["".join(board.squares) for board in boards]).encode("ascii")
    return _CODES[np.frombuffer(raw, dtype=np.uint8)].reshape(len(boards), BOARD_SQUARES)


def one_hot(codes: np.ndarray, extra_columns: int) -> np.ndarray:
    out = np.zeros((len(codes), PLANES * BOARD_SQUARES + extra_columns), dtype=np.float32)
    rows, squares = np.nonzero(codes)
    out[rows, (codes[rows, squares].astype(np.intp) - 1) * BOARD_SQUARES + squares] = 1.0
    return out


def side_to_move(boards: Sequence[Board]) -> np.ndarray:
    return np.fromiter((board.white_to_move for board in boards), dtype=bool, count=len(boards))


ENCODERS: Registry[Encoder] = Registry("encoder")
