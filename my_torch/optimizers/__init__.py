from my_torch.optimizers.base import OPTIMIZERS, Optimizer, make_optimizer
from my_torch.registry import discover

discover(__name__)

__all__ = ["OPTIMIZERS", "Optimizer", "make_optimizer"]
