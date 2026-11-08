from typing import Any

import numpy as np
import pytest

from my_torch.losses import SoftmaxCrossEntropy
from my_torch.network import Network, build_network
from my_torch.optimizers import OPTIMIZERS, Optimizer, make_optimizer

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
XOR_Y = np.array([0, 1, 1, 0])
XOR_NET = {
    "input": 2,
    "layers": [{"type": "dense", "units": 8, "activation": "tanh"}, {"type": "dense", "units": 2}],
}


def train_xor(optimizer: Optimizer, steps: int) -> tuple[list[float], Network]:
    net = build_network(XOR_NET, np.random.default_rng(0), {})
    loss = SoftmaxCrossEntropy()
    history = []
    for _ in range(steps):
        history.append(loss.forward(net.forward(XOR_X, training=True), XOR_Y))
        net.backward(loss.backward())
        optimizer.step(net.parameters(), optimizer.lr)
    return history, net


def test_optimizers_are_registered() -> None:
    assert OPTIMIZERS.names() == ("adam", "adamw", "sgd")


@pytest.mark.parametrize(
    ("spec", "steps"),
    [
        ({"type": "sgd", "lr": 0.5}, 1500),
        ({"type": "sgd", "lr": 0.1, "momentum": 0.9}, 500),
        ({"type": "sgd", "lr": 0.1, "momentum": 0.9, "nesterov": True}, 500),
        ({"type": "adam", "lr": 0.05}, 300),
        ({"type": "adamw", "lr": 0.05, "weight_decay": 0.01}, 300),
    ],
    ids=["sgd", "momentum", "nesterov", "adam", "adamw"],
)
def test_xor_is_solved(spec: dict[str, Any], steps: int) -> None:
    history, net = train_xor(make_optimizer(spec), steps)
    np.testing.assert_array_equal(net.predict(XOR_X), XOR_Y)
    assert history[-1] < 0.1 * history[0]


def run(optimizer: Optimizer, weight: np.ndarray, grads: list[list[float]]) -> np.ndarray:
    for grad in grads:
        optimizer.step([("w", weight, np.array(grad))], optimizer.lr)
    return weight


def test_adam_steps_checked_by_hand() -> None:
    lr, b1, b2, eps = 0.1, 0.9, 0.999, 1e-8
    g1, g2 = np.array([0.5, -0.1]), np.array([0.2, 0.3])
    weight = run(make_optimizer({"type": "adam", "lr": lr}), np.array([1.0, -2.0]), [g1, g2])
    m = (1 - b1) * g1
    v = (1 - b2) * g1**2
    expected = np.array([1.0, -2.0]) - lr * (m / (1 - b1)) / (np.sqrt(v / (1 - b2)) + eps)
    m = b1 * m + (1 - b1) * g2
    v = b2 * v + (1 - b2) * g2**2
    expected -= lr * (m / (1 - b1**2)) / (np.sqrt(v / (1 - b2**2)) + eps)
    np.testing.assert_allclose(weight, expected)
    # The first step of adam moves each weight by lr in the direction opposite to its gradient.
    first = run(make_optimizer({"type": "adam", "lr": lr}), np.array([1.0, -2.0]), [g1])
    np.testing.assert_allclose(first, [0.9, -1.9])


def test_adam_in_place_matches_the_formula_bit_for_bit() -> None:
    lr, decay, b1, b2, eps = 0.01, 0.1, 0.9, 0.999, 1e-8
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((4, 3)).astype(np.float32)
    expected = weight.copy()
    m, v = np.zeros_like(weight), np.zeros_like(weight)
    adam = make_optimizer({"type": "adam", "lr": lr, "weight_decay": decay})
    for step in range(1, 6):
        grad = rng.standard_normal((4, 3)).astype(np.float32)
        adam.step([("w", weight, grad)], lr)
        grad = grad + decay * expected
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad * grad
        expected -= lr * (m / (1 - b1**step)) / (np.sqrt(v / (1 - b2**step)) + eps)
    np.testing.assert_array_equal(weight, expected)
    assert weight.dtype == np.float32


def test_sgd_momentum_steps_checked_by_hand() -> None:
    sgd = make_optimizer({"type": "sgd", "lr": 0.1, "momentum": 0.5})
    np.testing.assert_allclose(run(sgd, np.array([1.0]), [[1.0], [1.0]]), [1.0 - 0.1 - 0.15])
    nesterov = make_optimizer({"type": "sgd", "lr": 0.1, "momentum": 0.5, "nesterov": True})
    np.testing.assert_allclose(run(nesterov, np.array([1.0]), [[1.0]]), [1.0 - 0.15])


def test_weight_decay_skips_biases_and_adamw_decouples_it() -> None:
    zero = [[0.0, 0.0]]
    sgd = make_optimizer({"type": "sgd", "lr": 0.1, "weight_decay": 0.5})
    np.testing.assert_allclose(run(sgd, np.ones((1, 2)), [zero]), [[0.95, 0.95]])
    np.testing.assert_allclose(run(sgd, np.ones(2), [[0.0, 0.0]]), [1.0, 1.0])
    adamw = make_optimizer({"type": "adamw", "lr": 0.1, "weight_decay": 0.5})
    np.testing.assert_allclose(run(adamw, np.ones((1, 2)), [zero]), [[0.95, 0.95]])
    adam = make_optimizer({"type": "adam", "lr": 0.1, "weight_decay": 0.5})
    np.testing.assert_allclose(run(adam, np.ones((1, 2)), [zero]), [[0.9, 0.9]])


def test_the_given_lr_is_used_and_float32_kept() -> None:
    weight = np.ones(2, dtype=np.float32)
    sgd = make_optimizer({"type": "sgd", "lr": 1.0})
    sgd.step([("w", weight, np.ones(2, dtype=np.float32))], lr=0.25)
    np.testing.assert_allclose(weight, [0.75, 0.75])
    assert weight.dtype == np.float32


@pytest.mark.parametrize(
    ("spec", "error", "message"),
    [
        ({"type": "sgd", "lr": 0}, ValueError, "lr must be positive"),
        ({"type": "sgd", "lr": 0.1, "weight_decay": -1}, ValueError, "weight_decay"),
        ({"type": "sgd", "lr": 0.1, "momentum": 1.0}, ValueError, "momentum"),
        ({"type": "sgd", "lr": 0.1, "nesterov": True}, ValueError, "nesterov needs"),
        ({"type": "adam", "lr": 0.1, "beta2": 1.0}, ValueError, "beta2"),
        ({"type": "adam", "lr": 0.1, "eps": 0}, ValueError, "eps"),
        ({"type": "adam", "lr": 0.1, "beta3": 0.5}, TypeError, "beta3"),
        ({"type": "rmsprop", "lr": 0.1}, LookupError, "unknown optimizer"),
    ],
)
def test_invalid_options(spec: dict[str, Any], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        make_optimizer(spec)


def test_unknown_options_of_the_base_class() -> None:
    class Plain(Optimizer):
        kind = "plain"

        def update(self, name: str, weight: np.ndarray, grad: np.ndarray, lr: float) -> None:
            pass

    with pytest.raises(TypeError, match=r"unknown plain option\(s\) \['speed'\]"):
        Plain(0.1, speed=2.0)


def test_state_round_trip_continues_the_same_steps() -> None:
    first = make_optimizer({"type": "adam", "lr": 0.05})
    _, net = train_xor(first, 10)
    twin = build_network(XOR_NET, np.random.default_rng(1), {})
    twin.set_weights(net.get_weights())
    second = make_optimizer({"type": "adam", "lr": 0.05})
    second.set_state(first.steps, first.get_state(), twin.parameters())
    loss = SoftmaxCrossEntropy()
    for optimizer, model in ((first, net), (second, twin)):
        for _ in range(10):
            loss.forward(model.forward(XOR_X, training=True), XOR_Y)
            model.backward(loss.backward())
            optimizer.step(model.parameters(), optimizer.lr)
    assert second.steps == first.steps == 20
    weights, twins = net.get_weights(), twin.get_weights()
    assert all(np.array_equal(weights[name], twins[name]) for name in weights)


def test_state_of_another_network_is_refused() -> None:
    optimizer = make_optimizer({"type": "adam", "lr": 0.05})
    _, net = train_xor(optimizer, 2)
    state = optimizer.get_state()
    wrong = {key.replace("0.dense", "9.dense"): value for key, value in state.items()}
    with pytest.raises(ValueError, match="does not match"):
        make_optimizer({"type": "adam", "lr": 0.05}).set_state(2, wrong, net.parameters())
