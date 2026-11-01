from collections.abc import Callable

import numpy as np

from my_torch.layers import Layer

STEP = 1e-6
TOLERANCE = 1e-6


def relative_error(analytic: np.ndarray, numeric: np.ndarray) -> float:
    scale = max(float(np.linalg.norm(analytic) + np.linalg.norm(numeric)), 1e-12)
    return float(np.linalg.norm(analytic - numeric)) / scale


def numerical_gradient(loss: Callable[[], float], array: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + STEP
        plus = loss()
        array[index] = original - STEP
        minus = loss()
        array[index] = original
        grad[index] = (plus - minus) / (2 * STEP)
    return grad


def assert_gradient(analytic: np.ndarray, loss: Callable[[], float], array: np.ndarray) -> None:
    error = relative_error(analytic, numerical_gradient(loss, array))
    assert error < TOLERANCE, f"relative error {error:.3e}"


def to_float64(layer: Layer) -> None:
    layer.params = {name: value.astype(np.float64) for name, value in layer.params.items()}
    layer.grads = {name: value.astype(np.float64) for name, value in layer.grads.items()}


def check_layer(layer: Layer, x: np.ndarray, rng: np.random.Generator) -> None:
    layer.build(x.shape[1:], rng)
    to_float64(layer)
    projection = rng.normal(size=layer.forward(x, training=False).shape)

    def loss() -> float:
        return float(np.sum(layer.forward(x, training=False) * projection))

    layer.forward(x, training=False)
    grad_input = layer.backward(projection)
    analytic = {name: grad.copy() for name, grad in layer.grads.items()}
    assert_gradient(grad_input, loss, x)
    for name, grad in analytic.items():
        assert_gradient(grad, loss, layer.params[name])
