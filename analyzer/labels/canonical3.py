from analyzer.constants import BLACK, CHECK, CHECKMATE, NOTHING, WHITE
from analyzer.fen import Board
from analyzer.labels.base import LABEL_SCHEMES, LabelError, LabelScheme, waiting_side

CLASSES = (NOTHING, CHECK, CHECKMATE)


@LABEL_SCHEMES.register("canonical3")
class Canonical3(LabelScheme):
    kind = "canonical3"
    classes = CLASSES

    def to_index(self, label: str, board: Board) -> int:
        if label == NOTHING:
            return 0
        state, _, color = label.partition(" ")
        if state not in (CHECK, CHECKMATE) or color not in (WHITE, BLACK):
            raise self.unknown(label)
        if color != waiting_side(board):
            raise LabelError(
                f"label '{label}' names the side to move, {self.kind} cannot encode it"
            )
        return self.classes.index(state)

    def to_label(self, index: int, board: Board) -> str:
        self.check_index(index)
        state = self.classes[index]
        return state if state == NOTHING else f"{state} {waiting_side(board)}"
