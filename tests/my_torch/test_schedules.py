import math
from dataclasses import dataclass
from typing import Any

import pytest

from my_torch.schedules import SCHEDULES, make_schedule

BASE_LR = 0.1


@dataclass(frozen=True)
class Record:
    train_loss: float
    val_loss: float | None


@dataclass(frozen=True)
class Log:
    epochs: tuple[Record, ...]


def history(val_losses: list[float | None], train_loss: float = 1.0) -> Log:
    return Log(tuple(Record(train_loss, value) for value in val_losses))


EMPTY = history([])


def test_schedules_are_registered() -> None:
    assert SCHEDULES.names() == ("constant", "cosine", "plateau", "step")


def test_constant() -> None:
    schedule = make_schedule({"type": "constant"}, epochs=10)
    assert [schedule.lr(epoch, BASE_LR, EMPTY) for epoch in (0, 5, 9)] == [BASE_LR] * 3


def test_step() -> None:
    schedule = make_schedule({"type": "step", "every": 3, "factor": 0.5}, epochs=10)
    rates = [schedule.lr(epoch, BASE_LR, EMPTY) for epoch in range(7)]
    assert rates == pytest.approx([0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.025])


def test_cosine() -> None:
    schedule = make_schedule({"type": "cosine", "min_lr": 0.01}, epochs=10)
    assert schedule.lr(0, BASE_LR, EMPTY) == pytest.approx(BASE_LR)
    assert schedule.lr(5, BASE_LR, EMPTY) == pytest.approx(0.055)
    assert schedule.lr(10, BASE_LR, EMPTY) == pytest.approx(0.01)
    assert schedule.lr(20, BASE_LR, EMPTY) == pytest.approx(0.01)
    expected = 0.01 + 0.09 * (1 + math.cos(math.pi * 0.3)) / 2
    assert schedule.lr(3, BASE_LR, EMPTY) == pytest.approx(expected)


def test_plateau_halves_after_patience_epochs_without_progress() -> None:
    schedule = make_schedule({"type": "plateau", "factor": 0.5, "patience": 2}, epochs=20)
    losses: list[float | None] = [1.0, 0.9, 0.95, 0.96, 0.97, 0.98, 0.5, 0.6]
    rates = [schedule.lr(n, BASE_LR, history(losses[:n])) for n in range(len(losses) + 1)]
    assert rates == pytest.approx([0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.025, 0.025, 0.025])


def test_plateau_respects_min_lr_and_falls_back_on_the_train_loss() -> None:
    schedule = make_schedule(
        {"type": "plateau", "factor": 0.1, "patience": 1, "min_lr": 0.005}, epochs=20
    )
    assert schedule.lr(5, BASE_LR, history([1.0, 2.0, 2.0, 2.0])) == pytest.approx(0.005)
    flat = history([None, None])
    assert schedule.lr(3, BASE_LR, flat) == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"type": "step", "every": 0}, "every"),
        ({"type": "step", "factor": 0}, "factor"),
        ({"type": "plateau", "factor": 1.5}, "factor"),
        ({"type": "plateau", "patience": 0}, "patience"),
        ({"type": "cosine", "min_lr": -1}, "min_lr"),
    ],
)
def test_invalid_options(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_schedule(spec, epochs=10)


def test_epochs_must_be_positive_and_unknown_options_rejected() -> None:
    with pytest.raises(ValueError, match="epochs"):
        make_schedule({"type": "constant"}, epochs=0)
    with pytest.raises(TypeError):
        make_schedule({"type": "constant", "rate": 2}, epochs=10)
