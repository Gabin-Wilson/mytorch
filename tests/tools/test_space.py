import math
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.hpo.space import (
    Param,
    Space,
    SpaceError,
    build_config,
    hidden_units,
    mlp_layers,
    parse_param,
    parse_space,
)

ROOT = Path(__file__).resolve().parents[2]
DRAWS = 6000
TEMPLATE = {"min_units": 256, "units_step": 32}
PARAMS = {
    "depth": {"type": "uniform", "low": 2, "high": 4, "step": 1},
    "width": {"type": "log_uniform", "low": 256, "high": 1024, "step": 32},
    "taper": {"type": "uniform", "low": 0.5, "high": 1.0},
    "activation": {"type": "categorical", "choices": ["elu"]},
    "dropout": {"type": "uniform", "low": 0.0, "high": 0.3},
    "lr": {"type": "log_uniform", "low": 0.0005, "high": 0.003, "key": "training.optimizer.lr"},
}
REFERENCE = {
    "depth": 2,
    "width": 512,
    "taper": 0.5,
    "activation": "elu",
    "dropout": 0.2,
    "lr": 0.001,
}


def draws(param: Param, count: int = DRAWS) -> list[Any]:
    rng = np.random.default_rng(0)
    return [param.sample(rng) for _ in range(count)]


def test_uniform_covers_its_range_evenly() -> None:
    values = np.array(draws(parse_param("dropout", PARAMS["dropout"])))
    assert values.min() >= 0 and values.max() <= 0.3
    assert values.mean() == pytest.approx(0.15, abs=0.005)
    assert np.mean(values < 0.1) == pytest.approx(1 / 3, abs=0.02)


def test_uniform_grid_gives_every_point_including_the_bounds() -> None:
    values = draws(parse_param("depth", PARAMS["depth"]))
    assert all(isinstance(value, int) for value in values)
    shares = [values.count(depth) / DRAWS for depth in (2, 3, 4)]
    assert shares == pytest.approx([1 / 3] * 3, abs=0.02)


def test_log_uniform_is_even_in_log_scale() -> None:
    values = np.array(draws(parse_param("lr", PARAMS["lr"])))
    assert values.min() >= 0.0005 and values.max() <= 0.003
    middle = (math.log(0.0005) + math.log(0.003)) / 2
    assert np.log(values).mean() == pytest.approx(middle, abs=0.02)
    assert np.mean(values < math.exp(middle)) == pytest.approx(0.5, abs=0.02)


def test_log_uniform_on_a_grid_gives_integers() -> None:
    values = draws(parse_param("width", PARAMS["width"]))
    assert all(isinstance(value, int) and value % 32 == 0 for value in values)
    assert min(values) == 256 and max(values) == 1024
    assert np.mean(np.array(values) <= 512) == pytest.approx(0.5, abs=0.03)


def test_categorical_draws_each_choice_evenly() -> None:
    spec = {"type": "categorical", "choices": [128, 256, 512], "key": "training.batch_size"}
    values = draws(parse_param("batch_size", spec))
    assert [values.count(size) / DRAWS for size in (128, 256, 512)] == pytest.approx(
        [1 / 3] * 3, abs=0.02
    )


def test_snap_clips_and_rounds_to_the_grid() -> None:
    width = parse_param("width", PARAMS["width"])
    assert (width.snap(100), width.snap(5000), width.snap(529), width.snap(527)) == (
        256,
        1024,
        544,
        512,
    )
    grid = {"type": "uniform", "low": 0.0, "high": 0.3, "step": 0.05, "key": "a"}
    rate = parse_param("rate", grid)
    assert rate.snap(0.16) == 0.15
    assert isinstance(rate.snap(0.16), float)
    assert parse_param("dropout", PARAMS["dropout"]).snap(-1) == 0.0


def test_space_draws_are_reproducible() -> None:
    space = parse_space(PARAMS, TEMPLATE)
    first = space.sample(np.random.default_rng(4))
    assert first == space.sample(np.random.default_rng(4))
    assert list(first) == list(PARAMS)
    assert space.names() == tuple(PARAMS)
    assert space.param("lr").key == "training.optimizer.lr"
    with pytest.raises(SpaceError, match="unknown parameter"):
        space.param("absent")


def test_template_widths() -> None:
    space = parse_space(PARAMS, TEMPLATE)
    assert hidden_units(REFERENCE, space) == [512, 256]
    assert hidden_units({**REFERENCE, "depth": 4, "width": 1024, "taper": 1.0}, space) == [1024] * 4
    # 600 x 0.7 = 420, rounded to 416; 600 x 0.49 = 294, rounded to 288; then the floor of 256.
    assert hidden_units({**REFERENCE, "depth": 4, "width": 600, "taper": 0.7}, space) == [
        608,
        416,
        288,
        256,
    ]


def test_mlp_layers_put_dropout_after_the_first_hidden_layer() -> None:
    space = parse_space(PARAMS, TEMPLATE)
    layers = mlp_layers({**REFERENCE, "depth": 3, "taper": 1.0}, space, 3)
    assert [layer["type"] for layer in layers] == ["dense", "dropout", "dense", "dense", "dense"]
    assert layers[1] == {"type": "dropout", "rate": 0.2}
    assert layers[-1] == {"type": "dense", "units": 3}
    assert {layer.get("activation") for layer in layers[:-1] if layer["type"] == "dense"} == {"elu"}


def test_the_reference_is_inside_the_space_and_rebuilt_exactly() -> None:
    with (ROOT / "configs" / "reference.conf").open("rb") as handle:
        base = tomllib.load(handle)
    space = parse_space(PARAMS, TEMPLATE)
    config = build_config(base, REFERENCE, space)
    assert config == base
    changed = build_config(base, {**REFERENCE, "lr": 0.002, "depth": 3}, space)
    assert changed["training"]["optimizer"] == {**base["training"]["optimizer"], "lr": 0.002}
    assert len(changed["network"]["layers"]) == len(base["network"]["layers"]) + 1
    assert base["training"]["optimizer"]["lr"] == 0.001


@pytest.mark.parametrize(
    ("name", "spec", "message"),
    [
        ("lr", {"type": "normal", "low": 0, "high": 1, "key": "a"}, r"params\.lr\.type"),
        ("lr", {"type": "uniform", "low": 1, "high": 1, "key": "a"}, "low < high"),
        ("lr", {"type": "log_uniform", "low": 0, "high": 1, "key": "a"}, r"lr\.low"),
        ("lr", {"type": "uniform", "low": 0, "high": 1, "step": 0.3, "key": "a"}, r"lr\.step"),
        ("lr", {"type": "uniform", "low": 0, "high": 1, "step": -1, "key": "a"}, r"lr\.step"),
        ("lr", {"type": "uniform", "low": 0, "high": 1}, r"lr\.key: required"),
        ("lr", {"type": "uniform", "low": 0, "high": 1, "key": "a..b"}, r"lr\.key"),
        ("lr", {"type": "uniform", "low": 0, "high": 1, "key": "a", "mean": 0}, r"lr\.mean"),
        ("lr", {"type": "categorical", "choices": [], "key": "a"}, r"lr\.choices"),
        ("lr", {"type": "categorical", "choices": [1, 1], "key": "a"}, "duplicate"),
        ("lr", {"type": "categorical", "choices": [1], "low": 0, "key": "a"}, "choices only"),
        ("lr", {"type": "uniform", "low": 0, "high": 1, "choices": [1], "key": "a"}, "categorical"),
        ("depth", {"type": "uniform", "low": 2, "high": 4, "key": "a"}, "template parameter"),
        ("lr", 3, r"lr: must be a table"),
    ],
)
def test_invalid_parameters(name: str, spec: Any, message: str) -> None:
    with pytest.raises(SpaceError, match=message):
        parse_param(name, spec)


@pytest.mark.parametrize(
    ("params", "template", "message"),
    [
        ({key: v for key, v in PARAMS.items() if key != "taper"}, TEMPLATE, r"params\.taper"),
        ({**PARAMS, "depth": {"type": "uniform", "low": 1, "high": 3}}, TEMPLATE, "integer step"),
        (
            {**PARAMS, "depth": {"type": "categorical", "choices": [0, 2]}},
            TEMPLATE,
            "out of range",
        ),
        ({**PARAMS, "taper": {"type": "uniform", "low": 0.5, "high": 2}}, TEMPLATE, "taper"),
        ({**PARAMS, "dropout": {"type": "uniform", "low": 0, "high": 1}}, TEMPLATE, "dropout"),
        ({**PARAMS, "activation": {"type": "categorical", "choices": [1]}}, TEMPLATE, "names"),
        (PARAMS, {"min_units": 0, "units_step": 32}, r"template\.min_units"),
        (PARAMS, {**TEMPLATE, "max_units": 4}, r"template\.max_units"),
        (PARAMS, [], "template: must be a table"),
        ({}, TEMPLATE, "params: must be a non-empty table"),
    ],
)
def test_invalid_spaces(params: Any, template: Any, message: str) -> None:
    with pytest.raises(SpaceError, match=message):
        parse_space(params, template)


def test_space_is_a_frozen_value() -> None:
    space = parse_space(PARAMS, TEMPLATE)
    assert isinstance(space, Space)
    with pytest.raises(AttributeError):
        space.min_units = 1  # type: ignore[misc]
