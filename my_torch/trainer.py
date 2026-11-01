from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields
from typing import Any, Self

from my_torch.defaults import EARLY_STOPPING, LOSS, SCHEDULE, VAL_RATIO

OPTIONAL_TRAINING = {
    "val_ratio": VAL_RATIO,
    "loss": LOSS,
    "schedule": SCHEDULE,
    "early_stopping": EARLY_STOPPING,
}


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    seed: int
    val_ratio: float
    loss: Mapping[str, Any]
    optimizer: Mapping[str, Any]
    schedule: Mapping[str, Any]
    early_stopping: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {field.name: deepcopy(getattr(self, field.name)) for field in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"{unknown[0]}: unknown training entry")
        values = {**deepcopy(OPTIONAL_TRAINING), **deepcopy(dict(data))}
        missing = sorted(names - set(values))
        if missing:
            raise ValueError(f"{missing[0]}: missing training entry")
        for key in ("epochs", "batch_size"):
            _check_int(key, values[key], minimum=1)
        _check_int("seed", values["seed"], minimum=0)
        ratio = values["val_ratio"]
        if isinstance(ratio, bool) or not isinstance(ratio, int | float) or not 0 <= ratio < 1:
            raise ValueError(f"val_ratio: must be in [0, 1), got {ratio!r}")
        for key in ("loss", "optimizer", "schedule", "early_stopping"):
            if not isinstance(values[key], Mapping):
                raise ValueError(f"{key}: must be a table, got {values[key]!r}")
        for key in ("loss", "optimizer", "schedule"):
            if not isinstance(values[key].get("type"), str):
                raise ValueError(f"{key}.type: missing or not a string")
        return cls(**{key: values[key] for key in names})


def _check_int(key: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{key}: must be an integer of at least {minimum}, got {value!r}")
