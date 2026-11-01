from typing import Any

import numpy as np
import pytest
from gradcheck import assert_gradient, to_float64

from my_torch.losses import SoftmaxCrossEntropy
from my_torch.network import Network, build_network, expand_layers

SPEC = {
    "input": 6,
    "layers": [
        {"type": "dense", "units": 8, "activation": "relu"},
        {"type": "dense", "units": 4, "activation": {"type": "leaky_relu", "alpha": 0.1}},
        {"type": "dense", "units": 3},
    ],
}
METADATA = {"encoder": "test", "augment": ["mirror"]}


def network(seed: int = 0, spec: dict[str, Any] = SPEC) -> Network:
    return build_network(spec, np.random.default_rng(seed), METADATA)


def inputs(rows: int = 10, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, 6)).astype(np.float32)


def test_compact_layers_are_expanded_with_their_initializer() -> None:
    assert expand_layers(SPEC["layers"]) == [
        {"type": "dense", "units": 8, "init": "he_normal"},
        {"type": "relu"},
        {"type": "dense", "units": 4, "init": "he_normal"},
        {"type": "leaky_relu", "alpha": 0.1},
        {"type": "dense", "units": 3, "init": "xavier_uniform"},
    ]
    explicit = [{"type": "dense", "units": 2, "init": "zeros"}, {"type": "tanh"}]
    assert expand_layers(explicit) == explicit


def test_parameter_names_and_count() -> None:
    net = network()
    names = [name for name, _, _ in net.parameters()]
    assert names == ["0.dense.W", "0.dense.b", "2.dense.W", "2.dense.b", "4.dense.W", "4.dense.b"]
    assert net.param_count() == 6 * 8 + 8 + 8 * 4 + 4 + 4 * 3 + 3


def test_forward_gives_logits_per_row() -> None:
    logits = network().forward(inputs())
    assert logits.shape == (10, 3)
    assert logits.dtype == np.float32


def test_gradient_of_the_whole_network() -> None:
    net = network(seed=3)
    for layer in net.layers:
        to_float64(layer)
    x = inputs(seed=4).astype(np.float64)
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 2])
    loss = SoftmaxCrossEntropy(class_weights=[1.0, 2.0, 0.5])

    def value() -> float:
        return loss.forward(net.forward(x, training=True), y)

    value()
    net.backward(loss.backward())
    analytic = {name: grad.copy() for name, _, grad in net.parameters()}
    for name, weights, _ in net.parameters():
        assert_gradient(analytic[name], value, weights)


def test_predictions_do_not_depend_on_the_batch_size() -> None:
    net, x = network(), inputs(25)
    proba = net.predict_proba(x, batch_size=7)
    np.testing.assert_allclose(proba, net.predict_proba(x), rtol=1e-6)
    np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-6)
    np.testing.assert_array_equal(net.predict(x, batch_size=4), proba.argmax(axis=1))
    assert net.predict(np.empty((0, 6))).shape == (0,)
    with pytest.raises(ValueError, match="batch_size"):
        net.predict(x, batch_size=0)


def test_get_weights_returns_copies() -> None:
    net = network()
    weights = net.get_weights()
    weights["0.dense.W"][:] = 42
    assert not (net.get_weights()["0.dense.W"] == 42).any()


def test_set_weights_writes_in_place() -> None:
    source, target = network(seed=1), network(seed=2)
    buffers = [value for _, value, _ in target.parameters()]
    target.set_weights(source.get_weights())
    assert [value for _, value, _ in target.parameters()] == buffers
    np.testing.assert_array_equal(target.forward(inputs()), source.forward(inputs()))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda w: w.pop("4.dense.b"), r"missing \['4.dense.b'\]"),
        (lambda w: w.update({"9.dense.W": np.zeros(1)}), r"extra \['9.dense.W'\]"),
        (lambda w: w.update({"0.dense.b": np.zeros(3)}), r"0.dense.b: shape \(3,\)"),
    ],
)
def test_set_weights_rejects_mismatches(change: Any, message: str) -> None:
    net = network()
    weights = net.get_weights()
    change(weights)
    with pytest.raises(ValueError, match=message):
        net.set_weights(weights)


def test_spec_rebuilds_the_same_architecture() -> None:
    net = network(seed=5)
    rebuilt = build_network(net.spec(), np.random.default_rng(99), {})
    assert rebuilt.spec() == net.spec()
    rebuilt.set_weights(net.get_weights())
    np.testing.assert_array_equal(rebuilt.forward(inputs()), net.forward(inputs()))
    assert net.spec()["input"] == 6


def test_same_seed_same_network_and_metadata_copied() -> None:
    first, second = network(seed=7), network(seed=7)
    for (_, a, _), (_, b, _) in zip(first.parameters(), second.parameters(), strict=True):
        np.testing.assert_array_equal(a, b)
    first.metadata["augment"].append("color_swap")
    assert METADATA["augment"] == ["mirror"]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"input": 0, "layers": SPEC["layers"]}, "input must be"),
        ({"input": [6, True], "layers": SPEC["layers"]}, "input must be"),
        ({"layers": SPEC["layers"]}, "input must be"),
        ({"input": 6, "layers": []}, "at least one layer"),
        ({"input": 6, "layers": [{"type": "conv"}]}, r"layers\[0\]: unknown layer 'conv'"),
        ({"input": 6, "layers": [{"units": 3}]}, r"layers\[0\]: missing key 'type'"),
        ({"input": 6, "layers": [{"type": "dense", "unit": 3}]}, r"layers\[0\]: .*unit"),
        ({"input": 6, "layers": [{"type": "dense", "units": -1}]}, r"layers\[0\]: .*positive"),
    ],
)
def test_invalid_specs_are_rejected(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        network(spec=spec)
