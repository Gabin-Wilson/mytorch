import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from my_torch import backend
from my_torch.losses import make_loss
from my_torch.network import build_network
from my_torch.serialization import load, save
from my_torch.trainer import TrainConfig, fit

SPEC = {
    "input": 12,
    "layers": [
        {"type": "dense", "units": 16, "activation": "elu"},
        {"type": "dropout", "rate": 0.3},
        {"type": "dense", "units": 3},
    ],
}
TRAINING = TrainConfig.from_dict(
    {
        "epochs": 3,
        "batch_size": 16,
        "seed": 4,
        "optimizer": {"type": "adam", "lr": 0.01},
        "schedule": {"type": "plateau"},
    }
)


def gpu_available() -> bool:
    try:
        import cupy

        return bool(cupy.cuda.runtime.getDeviceCount())
    except Exception:
        return False


needs_gpu = pytest.mark.skipif(not gpu_available(), reason="cupy or a CUDA device is missing")


@pytest.fixture(autouse=True)
def numpy_afterwards() -> Iterator[None]:
    yield
    backend.use("numpy")


def data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((200, 12)).astype(np.float32)
    return x, (x[:, 0] > 0).astype(np.int64) + (x[:, 1] > 1)


def built(name: str) -> object:
    backend.use(name)
    return build_network(SPEC, np.random.default_rng(1), {})


def test_numpy_is_the_default() -> None:
    assert backend.active() == "numpy"
    assert backend.xp() is np
    array = np.ones(3, np.float32)
    assert backend.to_host(array) is array
    assert backend.array_module(array) is np
    network = built("numpy")
    assert network.xp is np
    assert isinstance(network.parameters()[0][1], np.ndarray)


def test_unknown_backend() -> None:
    with pytest.raises(ValueError, match="unknown backend 'torch'"):
        backend.use("torch")
    assert backend.active() == "numpy"


def test_missing_cupy_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(ValueError, match="needs the optional cupy package"):
        backend.use("cupy")
    assert backend.active() == "numpy"


@needs_gpu
def test_network_lives_on_the_gpu_and_answers_on_the_host() -> None:
    x, _ = data()
    reference = built("numpy")
    expected = reference.predict_proba(x)
    network = built("cupy")
    backend.use("numpy")
    # Each network keeps the backend it was built with.
    assert type(network.parameters()[0][1]).__module__.startswith("cupy")
    assert type(network.forward(x)).__module__.startswith("cupy")
    proba = network.predict_proba(x, batch_size=64)
    assert isinstance(proba, np.ndarray)
    np.testing.assert_allclose(proba, expected, atol=1e-5)
    assert isinstance(network.predict(x), np.ndarray)
    weights = network.get_weights()
    assert all(isinstance(value, np.ndarray) for value in weights.values())
    mean, std = network.predict_mc(x, 4, np.random.default_rng(2))
    ref_mean, ref_std = reference.predict_mc(x, 4, np.random.default_rng(2))
    np.testing.assert_allclose(mean, ref_mean, atol=1e-5)
    np.testing.assert_allclose(std, ref_std, atol=1e-5)


@needs_gpu
def test_training_matches_numpy() -> None:
    x, y = data()
    train, val = (x[:150], y[:150]), (x[150:], y[150:])
    histories, weights = [], []
    for name in ("numpy", "cupy"):
        network = built(name)
        histories.append(fit(network, train, val, TRAINING))
        weights.append(network.get_weights())
    for first, second in zip(histories[0].epochs, histories[1].epochs, strict=True):
        assert second.train_loss == pytest.approx(first.train_loss, rel=1e-4)
        assert second.val_accuracy == first.val_accuracy
    for name, value in weights[0].items():
        np.testing.assert_allclose(weights[1][name], value, rtol=1e-3, atol=1e-5)


@needs_gpu
def test_losses_match_numpy() -> None:
    rng = np.random.default_rng(3)
    logits = rng.standard_normal((32, 3)).astype(np.float32)
    y = rng.integers(0, 3, 32)
    specs = [
        {"type": "softmax_cross_entropy", "class_weights": [1.0, 2.0, 0.5]},
        {"type": "softmax_cross_entropy", "label_smoothing": 0.1},
        {"type": "mse"},
    ]
    for spec in specs:
        values, grads = [], []
        for name in ("numpy", "cupy"):
            backend.use(name)
            loss = make_loss(spec)
            values.append(loss.forward(backend.xp().asarray(logits), y))
            grads.append(backend.to_host(loss.backward()))
        assert values[1] == pytest.approx(values[0], rel=1e-5)
        np.testing.assert_allclose(grads[1], grads[0], atol=1e-6)


@needs_gpu
def test_a_gpu_network_saves_and_loads_with_numpy(tmp_path: Path) -> None:
    x, y = data()
    network = built("cupy")
    fit(network, (x, y), None, replace(TRAINING, epochs=1))
    expected = network.predict_proba(x)
    save(tmp_path / "gpu.nn", network, TRAINING, seed=1)
    backend.use("numpy")
    loaded = load(tmp_path / "gpu.nn")
    assert isinstance(loaded.network.parameters()[0][1], np.ndarray)
    np.testing.assert_allclose(loaded.network.predict_proba(x), expected, atol=1e-6)
