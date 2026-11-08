import tomllib
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from my_torch.defaults import CLASS_WEIGHT_MODES
from my_torch.losses import make_loss
from my_torch.network import build_network
from my_torch.optimizers import make_optimizer
from my_torch.registry import UnknownComponentError
from my_torch.schedules import make_schedule
from my_torch.trainer import TrainConfig

SECTIONS = ("network", "training", "metadata")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class NetworkConfig:
    network: Mapping[str, Any]
    training: TrainConfig
    metadata: Mapping[str, Any]


def load_config(path: str | Path) -> NetworkConfig:
    try:
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: invalid TOML: {error}") from None
    except OSError as error:
        raise ConfigError(f"{path}: {error.strerror or error}") from None
    try:
        return parse_config(data)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from None


def parse_config(data: Mapping[str, Any]) -> NetworkConfig:
    unknown = sorted(set(data) - set(SECTIONS))
    if unknown:
        raise ConfigError(f"{unknown[0]}: unknown section")
    for section in SECTIONS:
        if section not in data and section != "metadata":
            raise ConfigError(f"{section}: missing section")
        if not isinstance(data.get(section, {}), Mapping):
            raise ConfigError(f"{section}: must be a table")
    metadata = deepcopy(dict(data.get("metadata", {})))
    try:
        training = TrainConfig.from_dict(data["training"])
    except ValueError as error:
        raise ConfigError(f"training.{error}") from None
    _check_components(training)
    network = deepcopy(dict(data["network"]))
    _checked("network.", lambda: build_network(network, np.random.default_rng(), metadata))
    return NetworkConfig(network, training, metadata)


def merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _check_components(training: TrainConfig) -> None:
    loss = dict(training.loss)
    weights = loss.get("class_weights")
    if isinstance(weights, str):
        if weights not in CLASS_WEIGHT_MODES:
            raise ConfigError(
                f"training.loss.class_weights: unknown mode '{weights}' "
                f"(expected {', '.join(CLASS_WEIGHT_MODES)} or a list)"
            )
        # As in the trainer, "none" removes the option, so losses without weights accept it.
        if weights == CLASS_WEIGHT_MODES[0]:
            del loss["class_weights"]
        else:
            loss["class_weights"] = None
    _checked("training.loss: ", lambda: make_loss(loss))
    _checked("training.optimizer: ", lambda: make_optimizer(training.optimizer))
    _checked("training.schedule: ", lambda: make_schedule(training.schedule, training.epochs))


def _checked(prefix: str, build: Callable[[], object]) -> None:
    try:
        build()
    except (TypeError, ValueError, UnknownComponentError) as error:
        raise ConfigError(f"{prefix}{error}") from None
