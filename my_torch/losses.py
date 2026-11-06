from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from my_torch.backend import array_module
from my_torch.registry import Registry


class Loss(ABC):
    kind: ClassVar[str]

    @abstractmethod
    def forward(self, logits: np.ndarray, y: np.ndarray) -> float: ...

    @abstractmethod
    def backward(self) -> np.ndarray: ...


LOSSES: Registry[Loss] = Registry("loss")


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, classes: int, dtype: np.dtype) -> np.ndarray:
    xp = array_module(y)
    out = xp.zeros((len(y), classes), dtype=dtype)
    out[xp.arange(len(y)), y] = 1
    return out


@LOSSES.register("softmax_cross_entropy")
class SoftmaxCrossEntropy(Loss):
    kind = "softmax_cross_entropy"

    def __init__(
        self,
        class_weights: Sequence[float] | np.ndarray | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        self.class_weights = None if class_weights is None else np.asarray(class_weights, float)
        self.label_smoothing = label_smoothing
        self._grad: np.ndarray | None = None

    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        xp = array_module(logits)
        y = xp.asarray(y)
        classes = logits.shape[1]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        target = one_hot(y, classes, logits.dtype) * (1 - self.label_smoothing)
        target += self.label_smoothing / classes
        weights = (
            xp.ones(len(y)) if self.class_weights is None else xp.asarray(self.class_weights)[y]
        )
        total = weights.sum()
        per_sample = -(target * log_probs).sum(axis=1)
        scale = (weights / total).astype(logits.dtype)[:, None]
        self._grad = (np.exp(log_probs) - target) * scale
        return float((weights * per_sample).sum() / total)

    def backward(self) -> np.ndarray:
        if self._grad is None:
            raise RuntimeError("loss backward called before forward")
        return self._grad


@LOSSES.register("mse")
class MeanSquaredError(Loss):
    kind = "mse"

    def __init__(self) -> None:
        self._grad: np.ndarray | None = None

    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        # Class indices are compared to their one-hot vector.
        y = array_module(logits).asarray(y)
        target = y if y.shape == logits.shape else one_hot(y, logits.shape[1], logits.dtype)
        diff = logits - target
        self._grad = 2 * diff / diff.size
        return float(np.mean(diff * diff))

    def backward(self) -> np.ndarray:
        if self._grad is None:
            raise RuntimeError("loss backward called before forward")
        return self._grad


def make_loss(spec: Mapping[str, Any]) -> Loss:
    options = dict(spec)
    return LOSSES.get(options.pop("type"))(**options)
