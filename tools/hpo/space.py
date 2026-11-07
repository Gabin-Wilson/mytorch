import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from my_torch.config import merge

KINDS = ("uniform", "log_uniform", "categorical")
PARAM_FIELDS = ("type", "low", "high", "step", "choices", "key")
# Parameters read by the MLP template; every other parameter sets the config key it names.
TEMPLATE_PARAMS = ("depth", "width", "taper", "activation", "dropout")
TEMPLATE_KEYS = ("min_units", "units_step")
# Allowed values of the template parameters: (integer only, lowest, highest, highest included).
TEMPLATE_RULES = {
    "depth": (True, 1, math.inf, True),
    "width": (True, 1, math.inf, True),
    "taper": (False, 0, 1, True),
    "dropout": (False, 0, 1, False),
}
# Decimals kept when a value is put on its grid, so that 0.1 + 0.05 stays 0.15.
GRID_DECIMALS = 10


class SpaceError(Exception):
    pass


@dataclass(frozen=True)
class Param:
    name: str
    kind: str
    low: float = 0
    high: float = 0
    step: float | None = None
    choices: tuple[Any, ...] = ()
    key: str | None = None

    @property
    def integral(self) -> bool:
        return self.step is not None and all(
            isinstance(v, int) for v in (self.low, self.high, self.step)
        )

    @property
    def grid_size(self) -> int:
        return round((self.high - self.low) / self.step) + 1 if self.step else 0

    def sample(self, rng: np.random.Generator) -> Any:
        if self.kind == "categorical":
            return self.choices[int(rng.integers(len(self.choices)))]
        if self.kind == "uniform" and self.step:
            # Every point of the grid is equally likely, both bounds included.
            return self.snap(self.low + self.step * int(rng.integers(self.grid_size)))
        if self.kind == "log_uniform":
            return self.snap(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return self.snap(rng.uniform(self.low, self.high))

    def snap(self, value: float) -> Any:
        # Nearest allowed value: inside the bounds, then on the grid of step if there is one.
        value = min(max(float(value), self.low), self.high)
        if self.step:
            value = self.low + round((value - self.low) / self.step) * self.step
            value = round(value, GRID_DECIMALS)
        return round(value) if self.integral else float(value)


@dataclass(frozen=True)
class Space:
    params: tuple[Param, ...]
    min_units: int
    units_step: int

    def names(self) -> tuple[str, ...]:
        return tuple(param.name for param in self.params)

    def param(self, name: str) -> Param:
        for param in self.params:
            if param.name == name:
                return param
        raise SpaceError(f"unknown parameter {name}")

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        return {param.name: param.sample(rng) for param in self.params}


def parse_space(params: Any, template: Any) -> Space:
    if not isinstance(params, Mapping) or not params:
        raise SpaceError("params: must be a non-empty table")
    if not isinstance(template, Mapping):
        raise SpaceError("template: must be a table")
    unknown = sorted(set(template) - set(TEMPLATE_KEYS))
    if unknown:
        raise SpaceError(f"template.{unknown[0]}: unknown entry")
    for key in TEMPLATE_KEYS:
        value = template.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise SpaceError(f"template.{key}: must be a positive integer")
    missing = [name for name in TEMPLATE_PARAMS if name not in params]
    if missing:
        raise SpaceError(f"params.{missing[0]}: missing template parameter")
    parsed = tuple(parse_param(name, spec) for name, spec in params.items())
    for param in parsed:
        _check_template_values(param)
    return Space(parsed, template["min_units"], template["units_step"])


def parse_param(name: str, spec: Any) -> Param:
    where = f"params.{name}"
    if not isinstance(spec, Mapping):
        raise SpaceError(f"{where}: must be a table")
    unknown = sorted(set(spec) - set(PARAM_FIELDS))
    if unknown:
        raise SpaceError(f"{where}.{unknown[0]}: unknown entry")
    kind = spec.get("type")
    if kind not in KINDS:
        raise SpaceError(f"{where}.type: expected one of {', '.join(KINDS)}")
    key = spec.get("key")
    if key is not None and (not isinstance(key, str) or not all(key.split("."))):
        raise SpaceError(f"{where}.key: must be a dotted config key")
    if name in TEMPLATE_PARAMS and key is not None:
        raise SpaceError(f"{where}.key: a template parameter sets no key")
    if name not in TEMPLATE_PARAMS and key is None:
        raise SpaceError(f"{where}.key: required outside the template")
    if kind == "categorical":
        return Param(name, kind, choices=_choices(where, spec), key=key)
    if "choices" in spec:
        raise SpaceError(f"{where}.choices: only for categorical")
    low, high, step = spec.get("low"), spec.get("high"), spec.get("step")
    if not _number(low) or not _number(high) or low >= high:
        raise SpaceError(f"{where}: needs numbers low < high")
    if kind == "log_uniform" and low <= 0:
        raise SpaceError(f"{where}.low: must be positive for log_uniform")
    if step is not None:
        count = (high - low) / step if _number(step) and step > 0 else -1
        if count < 0 or abs(count - round(count)) > 1e-9:
            raise SpaceError(f"{where}.step: must be positive and divide high - low")
    return Param(name, kind, low, high, step, key=key)


def hidden_units(params: Mapping[str, Any], space: Space) -> list[int]:
    units = []
    for index in range(params["depth"]):
        width = params["width"] * params["taper"] ** index
        units.append(max(space.min_units, round(width / space.units_step) * space.units_step))
    return units


def mlp_layers(params: Mapping[str, Any], space: Space, outputs: int) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    for index, units in enumerate(hidden_units(params, space)):
        layers.append({"type": "dense", "units": units, "activation": params["activation"]})
        if index == 0:
            # As in the reference, a single dropout layer after the first hidden layer.
            layers.append({"type": "dropout", "rate": params["dropout"]})
    layers.append({"type": "dense", "units": outputs})
    return layers


def build_config(
    base: Mapping[str, Any], params: Mapping[str, Any], space: Space
) -> dict[str, Any]:
    # The output layer of the base is kept: its size follows the label scheme of the metadata.
    outputs = base["network"]["layers"][-1]["units"]
    config = merge(base, {"network": {"layers": mlp_layers(params, space, outputs)}})
    for param in space.params:
        if param.key:
            config = merge(config, _nested(param.key, params[param.name]))
    return config


def _nested(key: str, value: Any) -> dict[str, Any]:
    head, _, rest = key.partition(".")
    return {head: _nested(rest, value) if rest else value}


def _choices(where: str, spec: Mapping[str, Any]) -> tuple[Any, ...]:
    if set(spec) & {"low", "high", "step"}:
        raise SpaceError(f"{where}: categorical takes choices only")
    choices = spec.get("choices")
    if not isinstance(choices, list) or not choices:
        raise SpaceError(f"{where}.choices: must be a non-empty list")
    if len({repr(choice) for choice in choices}) != len(choices):
        raise SpaceError(f"{where}.choices: duplicate choice")
    return tuple(choices)


def _check_template_values(param: Param) -> None:
    if param.name == "activation":
        if param.kind != "categorical" or not all(isinstance(c, str) for c in param.choices):
            raise SpaceError("params.activation: must be a categorical of names")
        return
    if param.name not in TEMPLATE_RULES:
        return
    integer, lowest, highest, closed = TEMPLATE_RULES[param.name]
    values = param.choices if param.kind == "categorical" else (param.low, param.high)
    for value in values:
        inside = lowest <= value <= highest if closed else lowest <= value < highest
        whole = isinstance(value, int) and not isinstance(value, bool)
        if not _number(value) or not inside or (integer and not whole):
            raise SpaceError(f"params.{param.name}: value {value!r} out of range")
    if integer and param.kind != "categorical" and not param.integral:
        raise SpaceError(f"params.{param.name}: needs an integer step")


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
