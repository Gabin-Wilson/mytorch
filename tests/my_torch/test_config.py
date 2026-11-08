from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from my_torch.config import ConfigError, load_config, merge, parse_config

ROOT = Path(__file__).resolve().parents[2]
VALID = """
[network]
input = 4
layers = [{ type = "dense", units = 3, activation = "tanh" }, { type = "dense", units = 2 }]

[training]
epochs = 2
batch_size = 4
seed = 5
loss = { type = "softmax_cross_entropy", class_weights = "balanced" }
optimizer = { type = "sgd", lr = 0.1, momentum = 0.9 }

[metadata]
encoder = "onehot769"
augment = []
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "net.conf"
    path.write_text(text)
    return path


def valid() -> dict[str, Any]:
    return {
        "network": {"input": 4, "layers": [{"type": "dense", "units": 2}]},
        "training": {
            "epochs": 2,
            "batch_size": 4,
            "seed": 5,
            "optimizer": {"type": "adam", "lr": 0.01},
        },
    }


def test_valid_file(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID))
    assert config.network["layers"][0] == {"type": "dense", "units": 3, "activation": "tanh"}
    assert config.training.optimizer == {"type": "sgd", "lr": 0.1, "momentum": 0.9}
    assert config.training.schedule == {"type": "constant"}
    assert config.training.val_ratio == 0.1
    assert config.metadata == {"encoder": "onehot769", "augment": []}


def test_metadata_is_optional() -> None:
    assert parse_config(valid()).metadata == {}


def test_baseline_config_is_valid() -> None:
    config = load_config(ROOT / "configs" / "baseline.conf")
    assert config.network["input"] == 769
    assert config.metadata["encoder"] == "onehot769"


def test_invalid_toml_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(write(tmp_path, "[network\n"))
    with pytest.raises(ConfigError, match=r"absent.conf"):
        load_config(tmp_path / "absent.conf")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(optim={}), "optim: unknown section"),
        (lambda d: d.pop("network"), "network: missing section"),
        (lambda d: d.update(training=[1]), "training: must be a table"),
        (lambda d: d.update(metadata="x"), "metadata: must be a table"),
        (lambda d: d["network"].update(layers=[]), "network.a network needs at least one layer"),
        (lambda d: d["network"].update(input=-4), "network.input must be"),
        (
            lambda d: d["network"].update(layers=[{"type": "relu"}, {"type": "conv"}]),
            r"network.layers\[1\]: unknown layer 'conv'",
        ),
        (lambda d: d["training"].update(epochs=0), "training.epochs: must be"),
        (
            lambda d: d["training"].update(optimizer={"type": "rmsprop", "lr": 1}),
            "training.optimizer: unknown optimizer 'rmsprop'",
        ),
        (lambda d: d["training"]["optimizer"].update(lr=-1), "training.optimizer: lr"),
        (lambda d: d["training"]["optimizer"].update(beta=1), "training.optimizer: .*beta"),
        (
            lambda d: d["training"].update(schedule={"type": "step", "every": 0}),
            "training.schedule: every",
        ),
        (
            lambda d: d["training"].update(
                loss={"type": "softmax_cross_entropy", "class_weights": "auto"}
            ),
            "training.loss.class_weights: unknown mode 'auto'",
        ),
        (
            lambda d: d["training"].update(loss={"type": "hinge"}),
            "training.loss: unknown loss 'hinge'",
        ),
    ],
)
def test_errors_name_the_faulty_key(change: Callable[[dict[str, Any]], Any], message: str) -> None:
    data = valid()
    change(data)
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_file_errors_start_with_the_path(tmp_path: Path) -> None:
    path = write(tmp_path, VALID.replace("epochs = 2", "epochs = -2"))
    with pytest.raises(ConfigError, match=r"net.conf: training.epochs"):
        load_config(path)


def test_class_weights_list_is_accepted() -> None:
    data = merge(
        valid(), {"training": {"loss": {"type": "softmax_cross_entropy", "class_weights": [1, 2]}}}
    )
    assert parse_config(data).training.loss["class_weights"] == [1, 2]


def test_class_weights_none_suits_losses_without_weights() -> None:
    data = merge(valid(), {"training": {"loss": {"type": "mse", "class_weights": "none"}}})
    assert parse_config(data).training.loss == {"type": "mse", "class_weights": "none"}
    balanced = merge(valid(), {"training": {"loss": {"type": "mse", "class_weights": "balanced"}}})
    with pytest.raises(ConfigError, match=r"training\.loss: .*class_weights"):
        parse_config(balanced)


def test_merge_is_deep_and_replaces_lists() -> None:
    base = {
        "network": {"input": 4, "layers": [1, 2]},
        "training": {"seed": 1, "optimizer": {"lr": 1}},
    }
    overrides = {"network": {"layers": [3]}, "training": {"optimizer": {"type": "adam"}}, "new": 1}
    merged = merge(base, overrides)
    assert merged == {
        "network": {"input": 4, "layers": [3]},
        "training": {"seed": 1, "optimizer": {"lr": 1, "type": "adam"}},
        "new": 1,
    }
    assert base["network"]["layers"] == [1, 2]
    assert "type" not in base["training"]["optimizer"]
    merged["network"]["layers"].append(4)
    assert overrides["network"]["layers"] == [3]
    assert merge(base, {"network": 3})["network"] == 3
