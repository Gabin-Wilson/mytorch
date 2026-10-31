from abc import ABC, abstractmethod
from typing import ClassVar

from analyzer.constants import BLACK, WHITE
from analyzer.errors import AnalyzerError
from analyzer.fen import Board
from my_torch.registry import Registry


class LabelError(AnalyzerError):
    pass


class LabelScheme(ABC):
    kind: ClassVar[str]
    classes: ClassVar[tuple[str, ...]]

    @abstractmethod
    def to_index(self, label: str, board: Board) -> int: ...

    @abstractmethod
    def to_label(self, index: int, board: Board) -> str: ...

    def check_index(self, index: int) -> None:
        if not 0 <= index < len(self.classes):
            raise LabelError(f"class index {index} out of range for {self.kind}")

    def unknown(self, label: str) -> LabelError:
        return LabelError(f"unknown label '{label}' for {self.kind} (expected: {self.classes})")


def waiting_side(board: Board) -> str:
    return BLACK if board.white_to_move else WHITE


LABEL_SCHEMES: Registry[LabelScheme] = Registry("label scheme")
