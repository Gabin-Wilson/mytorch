from collections.abc import Sequence

import numpy as np

from analyzer.constants import BOARD_SQUARES
from analyzer.encoding.base import ENCODERS, PLANES, Encoder, one_hot, side_to_move, square_codes
from analyzer.fen import Board


@ENCODERS.register("onehot769")
class OneHot769(Encoder):
    kind = "onehot769"
    size = PLANES * BOARD_SQUARES + 1

    def encode(self, boards: Sequence[Board]) -> np.ndarray:
        out = one_hot(square_codes(boards), extra_columns=1)
        out[:, -1] = side_to_move(boards)
        return out
