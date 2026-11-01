from abc import abstractmethod
from typing import Any

import numpy as np

from my_torch.defaults import ELU_ALPHA, LEAKY_RELU_ALPHA
from my_torch.layers.base import LAYERS, Activation


class Cached(Activation):
    def __init__(self) -> None:
        super().__init__()
        self._input: np.ndarray | None = None
        self._output: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        self._input = x
        self._output = self.apply(x)
        return self._output

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._input is None or self._output is None:
            raise RuntimeError(f"{self.kind} backward called before forward")
        return grad_out * self.derivative(self._input, self._output)

    @abstractmethod
    def apply(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def derivative(self, x: np.ndarray, y: np.ndarray) -> np.ndarray: ...


@LAYERS.register("identity")
class Identity(Activation):
    kind = "identity"

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        return x

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        return grad_out


@LAYERS.register("relu")
class ReLU(Cached):
    kind = "relu"

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0)

    def derivative(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x > 0).astype(x.dtype)


@LAYERS.register("leaky_relu")
class LeakyReLU(Cached):
    kind = "leaky_relu"

    def __init__(self, alpha: float = LEAKY_RELU_ALPHA) -> None:
        super().__init__()
        self.alpha = alpha

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.where(x > 0, x, x * x.dtype.type(self.alpha))

    def derivative(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.where(x > 0, 1, self.alpha).astype(x.dtype)

    def options(self) -> dict[str, Any]:
        return {"alpha": self.alpha}


@LAYERS.register("elu")
class ELU(Cached):
    kind = "elu"

    def __init__(self, alpha: float = ELU_ALPHA) -> None:
        super().__init__()
        self.alpha = alpha

    def apply(self, x: np.ndarray) -> np.ndarray:
        alpha = x.dtype.type(self.alpha)
        return np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0)))

    def derivative(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.where(x > 0, 1, y + x.dtype.type(self.alpha)).astype(x.dtype)

    def options(self) -> dict[str, Any]:
        return {"alpha": self.alpha}


@LAYERS.register("tanh")
class Tanh(Cached):
    kind = "tanh"

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    def derivative(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 1 - y * y


@LAYERS.register("sigmoid")
class Sigmoid(Cached):
    kind = "sigmoid"

    def apply(self, x: np.ndarray) -> np.ndarray:
        # Written with tanh so that large negative inputs do not overflow exp.
        return 0.5 * (1 + np.tanh(0.5 * x))

    def derivative(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return y * (1 - y)
