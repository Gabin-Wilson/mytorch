from typing import Any

import numpy as np
import pytest

from my_torch.layers import LAYERS
from my_torch.layers.dropout import Dropout
from my_torch.network import Network, build_network

ROWS = 200_000


def dropout(rate: float, seed: int = 0) -> Dropout:
    layer = Dropout(rate)
    layer.build((4,), np.random.default_rng(seed))
    return layer


def network(rate: float, seed: int = 0) -> Network:
    spec: dict[str, Any] = {
        "input": 6,
        "layers": [
            {"type": "dense", "units": 32, "activation": "relu"},
            {"type": "dropout", "rate": rate},
            {"type": "dense", "units": 3},
        ],
    }
    return build_network(spec, np.random.default_rng(seed), {})


def inputs(rows: int = 20) -> np.ndarray:
    return np.random.default_rng(1).normal(size=(rows, 6)).astype(np.float32)


def test_expectation_is_kept_in_training() -> None:
    x = np.ones((ROWS, 4), dtype=np.float32)
    out = dropout(0.3).forward(x, training=True)
    assert out.dtype == np.float32
    assert out.mean() == pytest.approx(1.0, abs=0.005)
    assert (out == 0).mean() == pytest.approx(0.3, abs=0.005)
    np.testing.assert_allclose(out[out != 0], 1 / 0.7)


def test_inactive_in_inference_and_with_a_zero_rate() -> None:
    x = inputs()
    assert dropout(0.5).forward(x, training=False) is x
    assert dropout(0.0).forward(x, training=True) is x
    grad = np.ones_like(x)
    assert dropout(0.5).backward(grad) is grad


def test_backward_uses_the_forward_mask() -> None:
    layer = dropout(0.5)
    x = np.full((50, 4), 2.0, dtype=np.float32)
    out = layer.forward(x, training=True)
    np.testing.assert_array_equal(layer.backward(np.ones_like(x)), out / x)


def test_masks_follow_the_build_seed() -> None:
    x = np.ones((10, 4), dtype=np.float32)
    first, second, other = dropout(0.5, 3), dropout(0.5, 3), dropout(0.5, 4)
    np.testing.assert_array_equal(first.forward(x, True), second.forward(x, True))
    assert not np.array_equal(first.forward(x, True), other.forward(x, True))


def test_spec_round_trip_and_invalid_rates() -> None:
    assert LAYERS.get("dropout").from_spec({"type": "dropout", "rate": 0.2}).spec() == {
        "type": "dropout",
        "rate": 0.2,
    }
    for rate in (-0.1, 1.0, True, "0.5"):
        with pytest.raises(ValueError, match="dropout rate"):
            Dropout(rate)  # type: ignore[arg-type]


def test_training_before_build_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="before build"):
        Dropout(0.5).forward(np.ones((1, 2)), training=True)


def test_predict_mc_is_reproducible_with_a_fixed_seed() -> None:
    net, x = network(0.5), inputs()
    mean, std = net.predict_mc(x, samples=10, rng=np.random.default_rng(7))
    again = net.predict_mc(x, samples=10, rng=np.random.default_rng(7))
    other = net.predict_mc(x, samples=10, rng=np.random.default_rng(8))
    assert mean.shape == std.shape == (20, 3)
    assert mean.dtype == std.dtype == np.float32
    np.testing.assert_array_equal(mean, again[0])
    np.testing.assert_array_equal(std, again[1])
    assert not np.array_equal(mean, other[0])
    np.testing.assert_allclose(mean.sum(axis=1), 1, rtol=1e-5)
    assert (std > 0).any()


def test_predict_mc_matches_the_mean_of_single_passes() -> None:
    net, x = network(0.5), inputs()
    rng = np.random.default_rng(11)
    passes = []
    for layer in net.layers:
        if isinstance(layer, Dropout):
            layer.set_mc(rng)
    for _ in range(4):
        passes.append(net.predict_proba(x))
    for layer in net.layers:
        if isinstance(layer, Dropout):
            layer.set_mc(None)
    mean, std = net.predict_mc(x, samples=4, rng=np.random.default_rng(11))
    np.testing.assert_allclose(mean, np.mean(passes, axis=0), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(std, np.std(passes, axis=0), rtol=1e-3, atol=1e-6)


def test_predict_mc_leaves_inference_deterministic() -> None:
    net, x = network(0.5), inputs()
    before = net.predict_proba(x)
    net.predict_mc(x, samples=3, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(net.predict_proba(x), before)


def test_without_dropout_mc_equals_the_plain_prediction() -> None:
    net, x = network(0.0), inputs()
    mean, std = net.predict_mc(x, samples=3, rng=np.random.default_rng(0))
    np.testing.assert_allclose(mean, net.predict_proba(x), rtol=1e-6)
    np.testing.assert_allclose(std, 0, atol=1e-6)
    with pytest.raises(ValueError, match="samples"):
        net.predict_mc(x, samples=0, rng=np.random.default_rng(0))


def test_random_state_round_trip() -> None:
    net = network(0.5)
    saved = net.random_state()
    first = net.forward(inputs(), training=True)
    net.set_random_state(saved)
    assert np.array_equal(net.forward(inputs(), training=True), first)


def test_random_states_must_match_the_layers() -> None:
    net = network(0.5)
    states = net.random_state()
    with pytest.raises(ValueError, match="random states for"):
        net.set_random_state(states[:-1])
    with pytest.raises(ValueError, match="does not match"):
        net.set_random_state([None] * len(states))
    with pytest.raises(ValueError, match="no random state"):
        net.set_random_state([{"x": 1}] * len(states))
    with pytest.raises(ValueError, match="does not match"):
        Dropout(0.5).set_random_state({"x": 1})
