import numpy as np

from my_torch.defaults import ADAM_BETA1, ADAM_BETA2, ADAM_EPS
from my_torch.optimizers.base import OPTIMIZERS, Optimizer


@OPTIMIZERS.register("adam")
class Adam(Optimizer):
    kind = "adam"
    decoupled = False

    def __init__(
        self,
        lr: float,
        weight_decay: float = 0.0,
        beta1: float = ADAM_BETA1,
        beta2: float = ADAM_BETA2,
        eps: float = ADAM_EPS,
    ) -> None:
        super().__init__(lr, weight_decay)
        for label, beta in (("beta1", beta1), ("beta2", beta2)):
            if not 0 <= beta < 1:
                raise ValueError(f"{label} must be in [0, 1), got {beta}")
        if not eps > 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def update(self, name: str, weight: np.ndarray, grad: np.ndarray, lr: float) -> None:
        decay = self.decay(weight)
        if decay and self.decoupled:
            weight -= lr * decay * weight
        elif decay:
            grad = grad + decay * weight
        first, second = self.slots(name, weight, "m", "v")
        first *= self.beta1
        first += (1 - self.beta1) * grad
        second *= self.beta2
        second += (1 - self.beta2) * grad * grad
        first_hat = first / (1 - self.beta1**self.steps)
        second_hat = second / (1 - self.beta2**self.steps)
        weight -= lr * first_hat / (np.sqrt(second_hat) + self.eps)


@OPTIMIZERS.register("adamw")
class AdamW(Adam):
    kind = "adamw"
    decoupled = True
