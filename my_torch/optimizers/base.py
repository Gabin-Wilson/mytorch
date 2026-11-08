from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from my_torch.backend import array_module, to_host
from my_torch.registry import Registry

type Params = list[tuple[str, np.ndarray, np.ndarray]]


class Optimizer(ABC):
    kind: ClassVar[str]

    def __init__(self, lr: float, weight_decay: float = 0.0, **hp: float) -> None:
        if hp:
            raise TypeError(f"unknown {self.kind} option(s) {sorted(hp)}")
        if not lr > 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not weight_decay >= 0:
            raise ValueError(f"weight_decay must be positive or zero, got {weight_decay}")
        self.lr = lr
        self.weight_decay = weight_decay
        self.steps = 0
        self.state: dict[str, dict[str, np.ndarray]] = {}

    def step(self, params: Params, lr: float) -> None:
        self.steps += 1
        for name, weight, grad in params:
            self.update(name, weight, grad, lr)

    @abstractmethod
    def update(self, name: str, weight: np.ndarray, grad: np.ndarray, lr: float) -> None: ...

    def decay(self, weight: np.ndarray) -> float:
        # Biases and other 1-D parameters are not decayed.
        return self.weight_decay if weight.ndim > 1 else 0.0

    def slots(self, name: str, weight: np.ndarray, *names: str) -> list[np.ndarray]:
        state = self.state.setdefault(name, {})
        return [state.setdefault(slot, np.zeros_like(weight)) for slot in names]

    def get_state(self) -> dict[str, np.ndarray]:
        return {
            f"{name}/{slot}": to_host(value).copy()
            for name, slots in self.state.items()
            for slot, value in slots.items()
        }

    def set_state(self, steps: int, state: Mapping[str, np.ndarray], params: Params) -> None:
        weights = {name: weight for name, weight, _ in params}
        restored: dict[str, dict[str, np.ndarray]] = {}
        for key, value in state.items():
            name, _, slot = key.rpartition("/")
            if name not in weights or np.shape(value) != weights[name].shape:
                raise ValueError(f"optimizer state {key} does not match the network")
            restored.setdefault(name, {})[slot] = array_module(weights[name]).asarray(value)
        self.steps, self.state = steps, restored


OPTIMIZERS: Registry[Optimizer] = Registry("optimizer")


def make_optimizer(spec: Mapping[str, Any]) -> Optimizer:
    options = dict(spec)
    return OPTIMIZERS.get(options.pop("type"))(**options)
