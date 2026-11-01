from my_torch.layers.base import LAYERS, Activation, Layer
from my_torch.registry import discover

discover(__name__)

__all__ = ["LAYERS", "Activation", "Layer"]
