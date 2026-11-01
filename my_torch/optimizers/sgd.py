import numpy as np

from my_torch.defaults import SGD_MOMENTUM
from my_torch.optimizers.base import OPTIMIZERS, Optimizer


@OPTIMIZERS.register("sgd")
class SGD(Optimizer):
    kind = "sgd"

    def __init__(
        self,
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = SGD_MOMENTUM,
        nesterov: bool = False,
    ) -> None:
        super().__init__(lr, weight_decay)
        if not 0 <= momentum < 1:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if nesterov and momentum == 0:
            raise ValueError("nesterov needs a momentum")
        self.momentum = momentum
        self.nesterov = nesterov

    def update(self, name: str, weight: np.ndarray, grad: np.ndarray, lr: float) -> None:
        decay = self.decay(weight)
        if decay:
            grad = grad + decay * weight
        if self.momentum == 0:
            weight -= lr * grad
            return
        (velocity,) = self.slots(name, weight, "velocity")
        velocity *= self.momentum
        velocity += grad
        weight -= lr * (grad + self.momentum * velocity if self.nesterov else velocity)
