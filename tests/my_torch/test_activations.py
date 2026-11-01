from typing import Any

import numpy as np
import pytest
from gradcheck import check_layer

from my_torch.layers import LAYERS

ACTIVATIONS = ["identity", "relu", "leaky_relu", "elu", "tanh", "sigmoid"]
POINTS = np.array([[-2.0, -0.5, 0.5, 3.0]])

EXPECTED = {
    "identity": [-2.0, -0.5, 0.5, 3.0],
    "relu": [0.0, 0.0, 0.5, 3.0],
    "leaky_relu": [-0.02, -0.005, 0.5, 3.0],
    "elu": [np.expm1(-2.0), np.expm1(-0.5), 0.5, 3.0],
    "tanh": np.tanh([-2.0, -0.5, 0.5, 3.0]),
    "sigmoid": 1 / (1 + np.exp([2.0, 0.5, -0.5, -3.0])),
}


def make(name: str, **options: Any) -> Any:
    layer = LAYERS.get(name)(**options)
    layer.build((POINTS.shape[1],), np.random.default_rng(0))
    return layer


def test_all_activations_are_registered_without_parameters() -> None:
    for name in ACTIVATIONS:
        layer = make(name)
        assert layer.kind == name
        assert layer.params == layer.grads == {}
        assert layer.build((7,), np.random.default_rng(0)) == (7,)


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_known_values(name: str) -> None:
    np.testing.assert_allclose(make(name).forward(POINTS, training=False)[0], EXPECTED[name])


@pytest.mark.parametrize("name", ACTIVATIONS)
def test_gradients_match_finite_differences(name: str) -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 6))
    # Keeps inputs away from the kink of relu-like activations.
    x[np.abs(x) < 1e-3] = 0.5
    check_layer(LAYERS.get(name)(), x, rng)


@pytest.mark.parametrize(("name", "alpha"), [("leaky_relu", 0.2), ("elu", 0.7)])
def test_alpha_is_used_and_kept_in_the_spec(name: str, alpha: float) -> None:
    layer = make(name, alpha=alpha)
    spec = layer.spec()
    assert spec == {"type": name, "alpha": alpha}
    rebuilt = LAYERS.get(name).from_spec(spec)
    x = np.array([[-1.0]])
    np.testing.assert_allclose(rebuilt.forward(x, False), layer.forward(x, False))
    rng = np.random.default_rng(3)
    check_layer(LAYERS.get(name)(alpha=alpha), rng.normal(size=(3, 4)), rng)


def test_float32_is_kept_and_extremes_do_not_overflow() -> None:
    x = np.array([[-1000.0, 1000.0]], dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        for name in ACTIVATIONS:
            out = make(name).forward(x, training=True)
            assert out.dtype == np.float32
            assert np.isfinite(out).all()
    np.testing.assert_allclose(make("sigmoid").forward(x, False), [[0, 1]])


@pytest.mark.parametrize("name", ACTIVATIONS[1:])
def test_backward_before_forward(name: str) -> None:
    with pytest.raises(RuntimeError, match="before forward"):
        make(name).backward(np.ones((1, 4)))
