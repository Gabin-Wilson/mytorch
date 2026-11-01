from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from my_torch.defaults import DTYPE, NORMAL_STD, UNIFORM_LIMIT
from my_torch.registry import Registry

type InitSpec = str | Mapping[str, Any]


class Initializer(ABC):
    kind: ClassVar[str]

    @abstractmethod
    def __call__(
        self, shape: tuple[int, ...], fan_in: int, fan_out: int, rng: np.random.Generator
    ) -> np.ndarray: ...


INITIALIZERS: Registry[Initializer] = Registry("initializer")


@INITIALIZERS.register("zeros")
class Zeros(Initializer):
    kind = "zeros"

    def __call__(
        self, shape: tuple[int, ...], fan_in: int, fan_out: int, rng: np.random.Generator
    ) -> np.ndarray:
        return np.zeros(shape, dtype=DTYPE)


@INITIALIZERS.register("normal")
class Normal(Initializer):
    kind = "normal"

    def __init__(self, std: float = NORMAL_STD) -> None:
        self.std = std

    def __call__(
        self, shape: tuple[int, ...], fan_in: int, fan_out: int, rng: np.random.Generator
    ) -> np.ndarray:
        return rng.normal(0.0, self.std, shape).astype(DTYPE)


@INITIALIZERS.register("uniform")
class Uniform(Initializer):
    kind = "uniform"

    def __init__(self, limit: float = UNIFORM_LIMIT) -> None:
        self.limit = limit

    def __call__(
        self, shape: tuple[int, ...], fan_in: int, fan_out: int, rng: np.random.Generator
    ) -> np.ndarray:
        return rng.uniform(-self.limit, self.limit, shape).astype(DTYPE)


class VarianceScaling(Initializer):
    # Target variance = scale / fan, where fan is fan_in or the mean of fan_in and fan_out.
    scale: ClassVar[float]
    mode: ClassVar[str]
    uniform: ClassVar[bool]

    def __call__(
        self, shape: tuple[int, ...], fan_in: int, fan_out: int, rng: np.random.Generator
    ) -> np.ndarray:
        fan = fan_in if self.mode == "fan_in" else (fan_in + fan_out) / 2
        variance = self.scale / fan
        if self.uniform:
            limit = np.sqrt(3.0 * variance)
            return rng.uniform(-limit, limit, shape).astype(DTYPE)
        return rng.normal(0.0, np.sqrt(variance), shape).astype(DTYPE)


def _variance_scaling(name: str, scale: float, mode: str, uniform: bool) -> None:
    attributes = {"kind": name, "scale": scale, "mode": mode, "uniform": uniform}
    INITIALIZERS.register(name)(type(name.title().replace("_", ""), (VarianceScaling,), attributes))


_variance_scaling("xavier_uniform", 1.0, "fan_avg", uniform=True)
_variance_scaling("xavier_normal", 1.0, "fan_avg", uniform=False)
_variance_scaling("he_uniform", 2.0, "fan_in", uniform=True)
_variance_scaling("he_normal", 2.0, "fan_in", uniform=False)
_variance_scaling("lecun_uniform", 1.0, "fan_in", uniform=True)
_variance_scaling("lecun_normal", 1.0, "fan_in", uniform=False)


def make_initializer(spec: InitSpec) -> Initializer:
    if isinstance(spec, str):
        return INITIALIZERS.get(spec)()
    options = dict(spec)
    return INITIALIZERS.get(options.pop("type"))(**options)
