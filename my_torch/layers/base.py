from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self

import numpy as np

from my_torch.registry import Registry


class Layer(ABC):
    kind: ClassVar[str]

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    @abstractmethod
    def build(self, input_shape: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]: ...

    @abstractmethod
    def forward(self, x: np.ndarray, training: bool) -> np.ndarray: ...

    @abstractmethod
    def backward(self, grad_out: np.ndarray) -> np.ndarray: ...

    def options(self) -> dict[str, Any]:
        return {}

    def spec(self) -> dict[str, Any]:
        return {"type": self.kind, **self.options()}

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> Self:
        return cls(**{key: value for key, value in spec.items() if key != "type"})


class Activation(Layer):
    def build(self, input_shape: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
        return input_shape


LAYERS: Registry[Layer] = Registry("layer")
