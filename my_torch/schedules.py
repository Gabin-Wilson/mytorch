import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol

from my_torch.defaults import (
    MIN_LR,
    PLATEAU_FACTOR,
    PLATEAU_PATIENCE,
    STEP_EVERY,
    STEP_FACTOR,
)
from my_torch.registry import Registry


class EpochRecord(Protocol):
    @property
    def train_loss(self) -> float: ...

    @property
    def val_loss(self) -> float | None: ...


class TrainingHistory(Protocol):
    @property
    def epochs(self) -> Sequence[EpochRecord]: ...


class Schedule(ABC):
    kind: ClassVar[str]

    def __init__(self, epochs: int) -> None:
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
        self.epochs = epochs

    @abstractmethod
    def lr(self, epoch: int, base_lr: float, history: TrainingHistory) -> float: ...


SCHEDULES: Registry[Schedule] = Registry("schedule")


def _check_factor(factor: float) -> None:
    if not 0 < factor <= 1:
        raise ValueError(f"factor must be in (0, 1], got {factor}")


@SCHEDULES.register("constant")
class Constant(Schedule):
    kind = "constant"

    def lr(self, epoch: int, base_lr: float, history: TrainingHistory) -> float:
        return base_lr


@SCHEDULES.register("step")
class Step(Schedule):
    kind = "step"

    def __init__(self, epochs: int, every: int = STEP_EVERY, factor: float = STEP_FACTOR) -> None:
        super().__init__(epochs)
        if not isinstance(every, int) or every <= 0:
            raise ValueError(f"every must be a positive integer, got {every!r}")
        _check_factor(factor)
        self.every = every
        self.factor = factor

    def lr(self, epoch: int, base_lr: float, history: TrainingHistory) -> float:
        return base_lr * self.factor ** (epoch // self.every)


@SCHEDULES.register("cosine")
class Cosine(Schedule):
    kind = "cosine"

    def __init__(self, epochs: int, min_lr: float = MIN_LR) -> None:
        super().__init__(epochs)
        if min_lr < 0:
            raise ValueError(f"min_lr must be positive or zero, got {min_lr}")
        self.min_lr = min_lr

    def lr(self, epoch: int, base_lr: float, history: TrainingHistory) -> float:
        progress = min(epoch, self.epochs) / self.epochs
        return self.min_lr + (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2


@SCHEDULES.register("plateau")
class Plateau(Schedule):
    kind = "plateau"

    def __init__(
        self,
        epochs: int,
        factor: float = PLATEAU_FACTOR,
        patience: int = PLATEAU_PATIENCE,
        min_lr: float = MIN_LR,
    ) -> None:
        super().__init__(epochs)
        _check_factor(factor)
        if not isinstance(patience, int) or patience <= 0:
            raise ValueError(f"patience must be a positive integer, got {patience!r}")
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr

    def lr(self, epoch: int, base_lr: float, history: TrainingHistory) -> float:
        # Replays the history, so the schedule keeps no state of its own.
        lr, best, waited = base_lr, math.inf, 0
        for record in history.epochs:
            value = record.train_loss if record.val_loss is None else record.val_loss
            if value < best:
                best, waited = value, 0
                continue
            waited += 1
            if waited >= self.patience:
                lr, waited = max(lr * self.factor, self.min_lr), 0
        return lr


def make_schedule(spec: Mapping[str, Any], epochs: int) -> Schedule:
    options = dict(spec)
    return SCHEDULES.get(options.pop("type"))(epochs, **options)
