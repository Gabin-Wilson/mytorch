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
        # Two work buffers avoid a temporary array per operation, in the same order of operations.
        first, second, step, scale = self.slots(name, weight, "m", "v", "step", "scale")
        first *= self.beta1
        np.multiply(grad, 1 - self.beta1, out=step)
        first += step
        second *= self.beta2
        np.multiply(grad, 1 - self.beta2, out=step)
        step *= grad
        second += step
        np.divide(first, 1 - self.beta1**self.steps, out=step)
        step *= lr
        np.divide(second, 1 - self.beta2**self.steps, out=scale)
        np.sqrt(scale, out=scale)
        scale += self.eps
        step /= scale
        weight -= step


@OPTIMIZERS.register("adamw")
class AdamW(Adam):
    kind = "adamw"
    decoupled = True
