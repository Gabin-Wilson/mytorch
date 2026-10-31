from analyzer.constants import BLACK, CHECK, CHECKMATE, NOTHING, WHITE
from analyzer.fen import Board
from analyzer.labels.base import LABEL_SCHEMES, LabelScheme

CLASSES = (
    NOTHING,
    f"{CHECK} {WHITE}",
    f"{CHECK} {BLACK}",
    f"{CHECKMATE} {WHITE}",
    f"{CHECKMATE} {BLACK}",
)
_INDICES = {label: index for index, label in enumerate(CLASSES)}


@LABEL_SCHEMES.register("full5")
class Full5(LabelScheme):
    kind = "full5"
    classes = CLASSES

    def to_index(self, label: str, board: Board) -> int:
        if label not in _INDICES:
            raise self.unknown(label)
        return _INDICES[label]

    def to_label(self, index: int, board: Board) -> str:
        self.check_index(index)
        return self.classes[index]
