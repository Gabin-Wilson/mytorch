from typing import Any

import numpy as np

from my_torch.defaults import BIAS_INIT, DENSE_INIT
from my_torch.initializers import InitSpec, make_initializer
from my_torch.layers.base import LAYERS, Layer


@LAYERS.register("dense")
class Dense(Layer):
    kind = "dense"

    def __init__(
        self, units: int, init: InitSpec = DENSE_INIT, bias_init: InitSpec = BIAS_INIT
    ) -> None:
        super().__init__()
        if not isinstance(units, int) or isinstance(units, bool) or units <= 0:
            raise ValueError(f"dense units must be a positive integer, got {units!r}")
        self.units = units
        self.init = init
        self.bias_init = bias_init
        self._input: np.ndarray | None = None

    def build(self, input_shape: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        if len(input_shape) != 1:
            raise ValueError(f"dense expects a flat input, got shape {input_shape}")
        (fan_in,) = input_shape
        weights = make_initializer(self.init)((fan_in, self.units), fan_in, self.units, rng)
        bias = make_initializer(self.bias_init)((self.units,), fan_in, self.units, rng)
        self.params = {"W": weights, "b": bias}
        self.grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        return (self.units,)

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        self._input = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self._input is None:
            raise RuntimeError("dense backward called before forward")
        np.matmul(self._input.T, grad_out, out=self.grads["W"])
        np.sum(grad_out, axis=0, out=self.grads["b"])
        return grad_out @ self.params["W"].T

    def options(self) -> dict[str, Any]:
        return {"units": self.units, "init": self.init, "bias_init": self.bias_init}
