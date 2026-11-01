import numpy as np
import pytest
from gradcheck import check_layer

from my_torch.layers import LAYERS
from my_torch.layers.dense import Dense


def built(layer: Dense, inputs: int, seed: int = 0) -> Dense:
    layer.build((inputs,), np.random.default_rng(seed))
    return layer


def test_build_creates_float32_parameters_and_gradients() -> None:
    layer = Dense(4)
    assert layer.build((3,), np.random.default_rng(0)) == (4,)
    assert layer.params["W"].shape == layer.grads["W"].shape == (3, 4)
    assert layer.params["b"].shape == layer.grads["b"].shape == (4,)
    assert all(
        value.dtype == np.float32 for value in (*layer.params.values(), *layer.grads.values())
    )
    assert not layer.params["b"].any()


def test_forward_is_an_affine_map() -> None:
    layer = built(Dense(2), 3)
    layer.params["W"][:] = [[1, 0], [0, 1], [1, 1]]
    layer.params["b"][:] = [0.5, -1]
    x = np.array([[1, 2, 3]], dtype=np.float32)
    np.testing.assert_allclose(layer.forward(x, training=True), [[4.5, 4]])


def test_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(1)
    check_layer(Dense(5, bias_init={"type": "normal", "std": 0.1}), rng.normal(size=(4, 6)), rng)


def test_backward_fills_the_gradient_buffers_in_place() -> None:
    layer = built(Dense(3), 2)
    buffer = layer.grads["W"]
    x = np.ones((5, 2), dtype=np.float32)
    layer.forward(x, training=True)
    grad_input = layer.backward(np.ones((5, 3), dtype=np.float32))
    assert layer.grads["W"] is buffer
    np.testing.assert_allclose(buffer, np.full((2, 3), 5))
    np.testing.assert_allclose(layer.grads["b"], [5, 5, 5])
    assert grad_input.shape == x.shape


def test_spec_round_trip() -> None:
    layer = Dense(8, init="lecun_normal", bias_init={"type": "uniform", "limit": 0.1})
    spec = layer.spec()
    assert spec == {
        "type": "dense",
        "units": 8,
        "init": "lecun_normal",
        "bias_init": {"type": "uniform", "limit": 0.1},
    }
    assert LAYERS.get("dense").from_spec(spec).spec() == spec


def test_same_seed_same_weights() -> None:
    first, second = built(Dense(6), 4, seed=7), built(Dense(6), 4, seed=7)
    np.testing.assert_array_equal(first.params["W"], second.params["W"])


@pytest.mark.parametrize("units", [0, -3, 2.5, True])
def test_invalid_units_are_rejected(units: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        Dense(units)  # type: ignore[arg-type]


def test_flat_input_required() -> None:
    with pytest.raises(ValueError, match="flat input"):
        Dense(2).build((8, 8), np.random.default_rng(0))


def test_backward_before_forward() -> None:
    with pytest.raises(RuntimeError, match="before forward"):
        built(Dense(2), 3).backward(np.ones((1, 2)))
