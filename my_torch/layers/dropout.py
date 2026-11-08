from collections.abc import Mapping
from typing import Any

import numpy as np

from my_torch.backend import array_module
from my_torch.layers.base import LAYERS, Layer


@LAYERS.register("dropout")
class Dropout(Layer):
    kind = "dropout"

    def __init__(self, rate: float) -> None:
        super().__init__()
        if isinstance(rate, bool) or not isinstance(rate, int | float) or not 0 <= rate < 1:
            raise ValueError(f"dropout rate must be in [0, 1), got {rate!r}")
        self.rate = rate
        self._rng: np.random.Generator | None = None
        self._mc_rng: np.random.Generator | None = None
        self._mask: np.ndarray | None = None

    def build(self, input_shape: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        self._rng = rng.spawn(1)[0]
        return input_shape

    def set_mc(self, rng: np.random.Generator | None) -> None:
        self._mc_rng = rng

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        rng = self._mc_rng
        if rng is None and training:
            if self._rng is None:
                raise RuntimeError("dropout used in training before build")
            rng = self._rng
        if rng is None or self.rate == 0:
            self._mask = None
            return x
        # Inverted dropout: kept units are scaled so that the expected output equals the input.
        # The mask is drawn on the host, so a seed gives the same masks with every backend.
        keep = rng.random(x.shape, dtype=np.float32) >= self.rate
        self._mask = array_module(x).asarray(keep.astype(x.dtype) / x.dtype.type(1 - self.rate))
        return x * self._mask

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        return grad_out if self._mask is None else grad_out * self._mask

    def options(self) -> dict[str, Any]:
        return {"rate": self.rate}

    def random_state(self) -> dict[str, Any] | None:
        return None if self._rng is None else self._rng.bit_generator.state

    def set_random_state(self, state: Mapping[str, Any] | None) -> None:
        if (state is None) != (self._rng is None):
            raise ValueError("dropout random state does not match the layer")
        if self._rng is not None:
            self._rng.bit_generator.state = dict(state or {})
