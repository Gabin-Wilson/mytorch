import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from my_torch import serialization
from my_torch.network import Network, build_network
from my_torch.serialization import NetworkFileError, load, save
from my_torch.trainer import TrainConfig

SEED = 12
SPEC = {
    "input": 5,
    "layers": [
        {"type": "dense", "units": 7, "activation": "relu"},
        {"type": "dropout", "rate": 0.3},
        {"type": "dense", "units": 3},
    ],
}
METADATA = {"encoder": "onehot769", "labels": "full5", "augment": []}
TRAINING = {
    "epochs": 4,
    "batch_size": 8,
    "seed": 3,
    "optimizer": {"type": "adam", "lr": 0.001},
    "early_stopping": {"monitor": "val_loss", "patience": 2},
}


def make_network(seed: int = SEED) -> Network:
    return build_network(SPEC, np.random.default_rng(seed), METADATA)


def inputs() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(9, 5)).astype(np.float32)


@pytest.fixture
def saved(tmp_path: Path) -> Path:
    path = tmp_path / "net.nn"
    save(path, make_network(), TrainConfig.from_dict(TRAINING), seed=SEED)
    return path


def test_round_trip_is_exact(saved: Path) -> None:
    original = make_network()
    loaded = load(saved)
    assert loaded.network.spec() == original.spec()
    assert loaded.metadata == METADATA
    assert loaded.training == TrainConfig.from_dict(TRAINING)
    assert loaded.seed == SEED
    assert loaded.trained == {"epochs": 0, "best_val_accuracy": None}
    for name, value in original.get_weights().items():
        np.testing.assert_array_equal(loaded.network.get_weights()[name], value)
    np.testing.assert_array_equal(
        loaded.network.predict_proba(inputs()), original.predict_proba(inputs())
    )
    again = saved.with_name("again.nn")
    save(again, loaded.network, loaded.training, seed=loaded.seed, trained=loaded.trained)
    assert again.read_bytes() == saved.read_bytes()


def test_header_is_readable_on_two_lines(saved: Path) -> None:
    magic, header, _ = saved.read_bytes().split(b"\n", 2)
    assert magic == b"MYTORCH-NN 1"
    parsed = json.loads(header)
    assert parsed["format"] == 1
    assert parsed["network"]["layers"][0] == {
        "type": "dense",
        "units": 7,
        "init": "he_normal",
        "bias_init": "zeros",
    }
    assert [tensor["name"] for tensor in parsed["tensors"]] == [
        "0.dense.W",
        "0.dense.b",
        "3.dense.W",
        "3.dense.b",
    ]
    assert parsed["training"]["schedule"] == {"type": "constant"}


def test_trained_summary_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "trained.nn"
    trained = {"epochs": 9, "best_val_accuracy": 0.75}
    save(path, make_network(), TrainConfig.from_dict(TRAINING), trained=trained)
    assert load(path).trained == trained


def test_dropout_masks_follow_the_recorded_seed(saved: Path, tmp_path: Path) -> None:
    x = inputs()
    np.testing.assert_array_equal(
        load(saved).network.forward(x, training=True), make_network().forward(x, training=True)
    )
    unseeded = tmp_path / "unseeded.nn"
    save(unseeded, make_network(), TrainConfig.from_dict(TRAINING))
    first, second = load(unseeded).network, load(unseeded).network
    np.testing.assert_array_equal(first.forward(x, True), second.forward(x, True))


def test_failed_write_keeps_the_previous_file(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = saved.read_bytes()

    def broken(source: str, target: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(serialization.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        save(saved, make_network(seed=99), TrainConfig.from_dict(TRAINING))
    assert saved.read_bytes() == before
    assert [path.name for path in saved.parent.iterdir()] == [saved.name]


def rewrite_header(change: Callable[[dict[str, Any]], None]) -> Callable[[bytes], bytes]:
    def corrupt(content: bytes) -> bytes:
        magic, header, data = content.split(b"\n", 2)
        parsed = json.loads(header)
        change(parsed)
        return b"\n".join([magic, json.dumps(parsed).encode(), data])

    return corrupt


CORRUPTIONS: dict[str, tuple[Callable[[bytes], bytes], str]] = {
    "no-magic": (lambda c: b"HELLO" + c, "missing MYTORCH-NN header"),
    "empty": (lambda c: b"", "missing MYTORCH-NN header"),
    "unknown-version": (lambda c: c.replace(b"MYTORCH-NN 1", b"MYTORCH-NN 2", 1), "version '2'"),
    "invalid-json": (lambda c: c.replace(b'{"format"', b'{"format', 1), "invalid JSON header"),
    "truncated-weights": (lambda c: c[:-4], r"weight data has \d+ bytes, expected \d+"),
    "missing-tensor": (
        rewrite_header(lambda h: h["tensors"][1].update(name="0.dense.bias")),
        "missing tensor '0.dense.b'",
    ),
    "wrong-shape": (
        rewrite_header(lambda h: h["tensors"][0].update(shape=[7, 5])),
        "tensor '0.dense.W' has shape",
    ),
    "bad-offset": (
        rewrite_header(lambda h: h["tensors"][3].update(offset=10**6)),
        "invalid offset",
    ),
    "missing-key": (rewrite_header(lambda h: h.pop("training")), r"missing \['training'\]"),
    "header-format": (rewrite_header(lambda h: h.update(format=3)), "version '3'"),
    "not-an-object": (rewrite_header(lambda h: h.update(metadata=[])), "must be objects"),
    "tensors-not-a-list": (rewrite_header(lambda h: h.update(tensors={})), "must be a list"),
    "bad-seed": (rewrite_header(lambda h: h.update(seed=-1)), "seed must be"),
    "bad-training": (
        rewrite_header(lambda h: h["training"].update(epochs=0)),
        "invalid training config: epochs",
    ),
    "bad-network": (
        rewrite_header(lambda h: h["network"]["layers"][0].update(type="conv")),
        "invalid network: layers",
    ),
}


@pytest.mark.parametrize("case", sorted(CORRUPTIONS))
def test_corrupted_files_are_rejected(case: str, saved: Path) -> None:
    corrupt, message = CORRUPTIONS[case]
    saved.write_bytes(corrupt(saved.read_bytes()))
    with pytest.raises(NetworkFileError, match=message):
        load(saved)


def test_header_list_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.nn"
    path.write_bytes(b"MYTORCH-NN 1\n[]\n")
    with pytest.raises(NetworkFileError, match="not an object"):
        load(path)


def test_training_config_defaults_and_copies() -> None:
    config = TrainConfig.from_dict(TRAINING)
    assert config.val_ratio == 0.1
    assert config.loss == {"type": "softmax_cross_entropy"}
    data = config.to_dict()
    data["optimizer"]["lr"] = 1.0
    assert config.optimizer["lr"] == 0.001


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"epochs": 0}, "epochs: must be an integer of at least 1"),
        ({"batch_size": 2.5}, "batch_size"),
        ({"seed": True}, "seed"),
        ({"val_ratio": 1.0}, r"val_ratio: must be in \[0, 1\)"),
        ({"loss": "mse"}, "loss: must be a table"),
        ({"optimizer": {"lr": 0.1}}, "optimizer.type: missing"),
        ({"momentum": 0.9}, "momentum: unknown training entry"),
        ({"optimizer": None}, "optimizer: missing training entry"),
    ],
)
def test_training_config_validation(change: dict[str, Any], message: str) -> None:
    data = {key: value for key, value in {**TRAINING, **change}.items() if value is not None}
    with pytest.raises(ValueError, match=message):
        TrainConfig.from_dict(data)
