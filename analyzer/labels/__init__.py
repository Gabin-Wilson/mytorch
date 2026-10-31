from analyzer.labels.base import LABEL_SCHEMES, LabelError, LabelScheme, waiting_side
from my_torch.registry import discover

discover(__name__)

__all__ = ["LABEL_SCHEMES", "LabelError", "LabelScheme", "waiting_side"]
