from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from typing import Any, Protocol, runtime_checkable

import numpy as np

from my_torch import backend
from my_torch.backend import to_host
from my_torch.defaults import ACTIVATION_INITS, DENSE_INIT, DTYPE, PREDICT_BATCH_SIZE
from my_torch.layers import LAYERS, Layer
from my_torch.losses import softmax
from my_torch.registry import UnknownComponentError


@runtime_checkable
class Stochastic(Protocol):
    def set_mc(self, rng: np.random.Generator | None) -> None: ...


class Network:
    def __init__(
        self, layers: list[Layer], input_shape: tuple[int, ...], metadata: Mapping[str, Any]
    ) -> None:
        self.layers = list(layers)
        self.input_shape = tuple(input_shape)
        self.metadata: dict[str, Any] = deepcopy(dict(metadata))
        # The network keeps the backend active when it is built (numpy, or cupy on the GPU when
        # asked) and moves its weights there; inputs are moved to it, outputs come back as numpy.
        self.xp = backend.xp()
        for layer in self.layers:
            layer.params = {name: self.xp.asarray(value) for name, value in layer.params.items()}
            layer.grads = {name: self.xp.asarray(value) for name, value in layer.grads.items()}

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        x = self.xp.asarray(x)
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad: np.ndarray) -> None:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def parameters(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        return [
            (f"{index}.{layer.kind}.{name}", value, layer.grads[name])
            for index, layer in enumerate(self.layers)
            for name, value in layer.params.items()
        ]

    def predict_proba(self, x: np.ndarray, batch_size: int = PREDICT_BATCH_SIZE) -> np.ndarray:
        return np.concatenate([to_host(softmax(z)) for z in self._logits(x, batch_size)])

    def predict(self, x: np.ndarray, batch_size: int = PREDICT_BATCH_SIZE) -> np.ndarray:
        return np.concatenate([to_host(z.argmax(axis=1)) for z in self._logits(x, batch_size)])

    def predict_mc(
        self, x: np.ndarray, samples: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        if samples <= 0:
            raise ValueError(f"samples must be positive, got {samples}")
        stochastic = [layer for layer in self.layers if isinstance(layer, Stochastic)]
        total: Any = 0.0
        squares: Any = 0.0
        try:
            for layer in stochastic:
                layer.set_mc(rng)
            for _ in range(samples):
                proba = self.predict_proba(x).astype(np.float64)
                total = total + proba
                squares = squares + proba * proba
        finally:
            for layer in stochastic:
                layer.set_mc(None)
        mean = total / samples
        std = np.sqrt(np.maximum(squares / samples - mean * mean, 0))
        return mean.astype(DTYPE), std.astype(DTYPE)

    def get_weights(self) -> dict[str, np.ndarray]:
        return {name: to_host(value).copy() for name, value, _ in self.parameters()}

    def set_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        current = {name: value for name, value, _ in self.parameters()}
        if set(weights) != set(current):
            missing = sorted(set(current) - set(weights))
            extra = sorted(set(weights) - set(current))
            raise ValueError(f"weights do not match the network (missing {missing}, extra {extra})")
        for name, value in current.items():
            if np.shape(weights[name]) != value.shape:
                raise ValueError(
                    f"weight {name}: shape {np.shape(weights[name])}, expected {value.shape}"
                )
            value[...] = self.xp.asarray(weights[name])

    def random_state(self) -> list[dict[str, Any] | None]:
        return [layer.random_state() for layer in self.layers]

    def set_random_state(self, states: Sequence[Mapping[str, Any] | None]) -> None:
        if len(states) != len(self.layers):
            raise ValueError(f"{len(states)} random states for {len(self.layers)} layers")
        for layer, state in zip(self.layers, states, strict=True):
            layer.set_random_state(state)

    def spec(self) -> dict[str, Any]:
        shape: int | list[int] = (
            self.input_shape[0] if len(self.input_shape) == 1 else list(self.input_shape)
        )
        return {"input": shape, "layers": [layer.spec() for layer in self.layers]}

    def param_count(self) -> int:
        return sum(value.size for _, value, _ in self.parameters())

    def _logits(self, x: np.ndarray, batch_size: int) -> Iterator[np.ndarray]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        x = np.asarray(x, dtype=DTYPE)
        if len(x) == 0:
            yield self.forward(x, training=False)
        for start in range(0, len(x), batch_size):
            yield self.forward(x[start : start + batch_size], training=False)


def expand_layers(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for spec in specs:
        layer = dict(spec)
        activation = layer.pop("activation", None)
        expanded.append(layer)
        if activation is not None:
            expanded.append({"type": activation} if isinstance(activation, str) else activation)
    for index, layer in enumerate(expanded):
        if layer.get("type") == "dense" and "init" not in layer:
            following = expanded[index + 1].get("type") if index + 1 < len(expanded) else None
            layer["init"] = ACTIVATION_INITS.get(str(following), DENSE_INIT)
    return expanded


def build_network(
    spec: Mapping[str, Any], rng: np.random.Generator, metadata: Mapping[str, Any]
) -> Network:
    input_shape = _input_shape(spec.get("input"))
    shape = input_shape
    layers: list[Layer] = []
    for index, layer_spec in enumerate(expand_layers(spec.get("layers", []))):
        try:
            layer = LAYERS.get(layer_spec["type"]).from_spec(layer_spec)
            shape = layer.build(shape, rng)
        except (KeyError, TypeError, ValueError, UnknownComponentError) as error:
            raise ValueError(f"layers[{index}]: {_describe(error)}") from None
        layers.append(layer)
    if not layers:
        raise ValueError("a network needs at least one layer")
    return Network(layers, input_shape, metadata)


def _input_shape(value: Any) -> tuple[int, ...]:
    shape = (value,) if isinstance(value, int) else tuple(value) if isinstance(value, list) else ()
    if not shape or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in shape):
        raise ValueError(f"input must be a positive integer or a list of them, got {value!r}")
    return shape


def _describe(error: Exception) -> str:
    if isinstance(error, KeyError):
        return f"missing key {error}"
    return str(error)
