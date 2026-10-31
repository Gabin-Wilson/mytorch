from analyzer.encoding.base import ENCODERS, Encoder
from my_torch.registry import discover

discover(__name__)

__all__ = ["ENCODERS", "Encoder"]
