import json
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Self

import numpy as np

from my_torch.backend import to_host
from my_torch.checkpoint import CheckpointError, group, load_checkpoint, save_checkpoint
from my_torch.defaults import (
    CLASS_WEIGHT_MODES,
    EARLY_STOPPING,
    FALLBACK_MONITOR,
    LOSS,
    SCHEDULE,
    STOP_MIN_DELTA,
    STOP_MONITOR,
    STOP_RESTORE_BEST,
    VAL_RATIO,
)
from my_torch.losses import Loss, make_loss
from my_torch.metrics import classification_report, log_loss
from my_torch.network import Network
from my_torch.optimizers import Optimizer, make_optimizer
from my_torch.schedules import make_schedule

OPTIONAL_TRAINING = {
    "val_ratio": VAL_RATIO,
    "loss": LOSS,
    "schedule": SCHEDULE,
    "early_stopping": EARLY_STOPPING,
}
# Monitored value of early stopping, and whether it should go down.
MONITORS = {
    "val_loss": True,
    "val_accuracy": False,
    "val_macro_f1": False,
    "train_loss": True,
    "train_accuracy": False,
}
STOP_OPTIONS = ("monitor", "patience", "min_delta", "restore_best")

type Dataset = tuple[np.ndarray, np.ndarray]
type Weights = Mapping[str, np.ndarray]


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
        _check_early_stopping(values["early_stopping"])
        return cls(**{key: values[key] for key in names})


@dataclass(frozen=True)
class EpochLog:
    epoch: int
    lr: float
    seconds: float
    train_loss: float
    train_accuracy: float
    val_loss: float | None
    val_accuracy: float | None
    val_macro_f1: float | None


@dataclass(frozen=True)
class History:
    epochs: tuple[EpochLog, ...]
    best_epoch: int
    stopped_early: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": [asdict(log) for log in self.epochs],
            "best_epoch": self.best_epoch,
            "stopped_early": self.stopped_early,
        }


type Callback = Callable[[EpochLog], None]


def fit(
    net: Network,
    train: Dataset,
    val: Dataset | None,
    cfg: TrainConfig,
    callbacks: Sequence[Callback] = (),
    checkpoint: str | Path | None = None,
) -> History:
    x, y = train
    if len(x) == 0:
        raise ValueError("the training set is empty")
    if val is not None and len(val[0]) == 0:
        val = None
    rng = np.random.default_rng(cfg.seed)
    classes = net.forward(x[:1]).shape[1]
    loss = make_loss(resolve_loss(cfg.loss, y, classes))
    optimizer = make_optimizer(cfg.optimizer)
    schedule = make_schedule(cfg.schedule, cfg.epochs)
    stopper = EarlyStopping(cfg.early_stopping, has_val=val is not None)
    state = TrainingState(cfg, net, rng, optimizer, stopper)
    # With a checkpoint, the state is saved after each epoch, and an existing file is resumed.
    logs = state.resume(checkpoint) if checkpoint and Path(checkpoint).exists() else []
    while len(logs) < cfg.epochs and not stopper.stopped:
        start = time.perf_counter()
        lr = schedule.lr(len(logs), optimizer.lr, History(tuple(logs), 0, False))
        train_loss, train_accuracy = _train_epoch(
            net, train, cfg.batch_size, loss, optimizer, lr, rng
        )
        val_loss, val_accuracy, val_f1 = _evaluate(net, val, classes)
        seconds = time.perf_counter() - start
        log = EpochLog(
            len(logs) + 1, lr, seconds, train_loss, train_accuracy, val_loss, val_accuracy, val_f1
        )
        logs.append(log)
        for callback in callbacks:
            callback(log)
        stopper.update(log, net)
        if checkpoint:
            state.save(checkpoint, logs)
    stopper.restore(net, logs[-1].epoch)
    return History(tuple(logs), stopper.best_epoch, stopper.stopped)


def resolve_loss(spec: Mapping[str, Any], y: np.ndarray, classes: int) -> dict[str, Any]:
    resolved = dict(spec)
    weights = resolved.get("class_weights")
    if weights is None or weights == CLASS_WEIGHT_MODES[0]:
        resolved.pop("class_weights", None)
    elif weights == CLASS_WEIGHT_MODES[1]:
        # Each present class weighs n / (present * count): every class adds up to the same total
        # and the weights of all samples still sum to n.
        counts = np.bincount(y, minlength=classes).astype(float)
        present = np.count_nonzero(counts)
        balanced = np.divide(len(y), present * counts, out=np.zeros(classes), where=counts > 0)
        resolved["class_weights"] = balanced
    elif len(weights) != classes:
        raise ValueError(f"loss.class_weights has {len(weights)} values for {classes} classes")
    return resolved


class EarlyStopping:
    def __init__(self, options: Mapping[str, Any], has_val: bool) -> None:
        enabled = bool(options)
        monitor = options.get("monitor", STOP_MONITOR)
        self.monitor = monitor if has_val or not monitor.startswith("val_") else FALLBACK_MONITOR
        self.lower_is_better = MONITORS[self.monitor]
        self.patience: int | None = options.get("patience") if enabled else None
        self.min_delta = options.get("min_delta", STOP_MIN_DELTA)
        self.restore_best = enabled and options.get("restore_best", STOP_RESTORE_BEST)
        self.best_value: float | None = None
        self.best_epoch = 0
        self.best_weights: dict[str, np.ndarray] | None = None
        self.waited = 0
        self.stopped = False

    def update(self, log: EpochLog, net: Network) -> bool:
        value = getattr(log, self.monitor)
        if self.best_value is None or self._improves(value, self.best_value):
            self.best_value, self.best_epoch, self.waited = value, log.epoch, 0
            if self.restore_best:
                self.best_weights = net.get_weights()
            return False
        self.waited += 1
        self.stopped = self.patience is not None and self.waited >= self.patience
        return self.stopped

    def restore(self, net: Network, last_epoch: int) -> None:
        if self.best_weights is not None and self.best_epoch != last_epoch:
            net.set_weights(self.best_weights)

    def state(self) -> dict[str, Any]:
        return {
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "waited": self.waited,
            "stopped": self.stopped,
        }

    def load_state(self, state: Mapping[str, Any], best_weights: Weights | None) -> None:
        self.best_value, self.best_epoch = state["best_value"], state["best_epoch"]
        self.waited, self.stopped = state["waited"], state["stopped"]
        self.best_weights = dict(best_weights) if self.restore_best and best_weights else None

    def _improves(self, value: float, best: float) -> bool:
        if self.lower_is_better:
            return value < best - self.min_delta
        return value > best + self.min_delta


@dataclass(frozen=True)
class TrainingState:
    cfg: TrainConfig
    net: Network
    rng: np.random.Generator
    optimizer: Optimizer
    stopper: EarlyStopping

    def save(self, path: str | Path, logs: Sequence[EpochLog]) -> None:
        meta = {
            **self.identity(),
            "logs": [asdict(log) for log in logs],
            "rng": self.rng.bit_generator.state,
            "layers": self.net.random_state(),
            "optimizer_steps": self.optimizer.steps,
            "stopper": self.stopper.state(),
        }
        arrays = {f"weights/{name}": value for name, value in self.net.get_weights().items()}
        best = self.stopper.best_weights or {}
        arrays.update({f"best/{name}": value for name, value in best.items()})
        arrays.update({f"optimizer/{key}": v for key, v in self.optimizer.get_state().items()})
        save_checkpoint(path, meta, arrays)

    def resume(self, path: str | Path) -> list[EpochLog]:
        meta, arrays = load_checkpoint(path)
        if {key: meta.get(key) for key in self.identity()} != self.identity():
            raise CheckpointError(
                f"{path}: checkpoint of another training, remove it to start over"
            )
        self.net.set_weights(group(arrays, "weights"))
        self.net.set_random_state(meta["layers"])
        self.rng.bit_generator.state = meta["rng"]
        params = self.net.parameters()
        self.optimizer.set_state(meta["optimizer_steps"], group(arrays, "optimizer"), params)
        self.stopper.load_state(meta["stopper"], group(arrays, "best"))
        return [EpochLog(**log) for log in meta["logs"]]

    def identity(self) -> dict[str, Any]:
        # Through JSON, as in the file, so that tuples and lists compare equal.
        return json.loads(json.dumps({"config": self.cfg.to_dict(), "network": self.net.spec()}))


def _train_epoch(
    net: Network,
    train: Dataset,
    batch_size: int,
    loss: Loss,
    optimizer: Optimizer,
    lr: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    x, y = train
    order = rng.permutation(len(x))
    total, correct = 0.0, 0
    for start in range(0, len(x), batch_size):
        batch = order[start : start + batch_size]
        logits = net.forward(x[batch], training=True)
        total += loss.forward(logits, y[batch]) * len(batch)
        correct += int((to_host(logits.argmax(axis=1)) == y[batch]).sum())
        net.backward(loss.backward())
        optimizer.step(net.parameters(), lr)
    return total / len(x), correct / len(x)


def _evaluate(
    net: Network, val: Dataset | None, classes: int
) -> tuple[float | None, float | None, float | None]:
    if val is None:
        return None, None, None
    x, y = val
    proba = net.predict_proba(x)
    report = classification_report(y, proba.argmax(axis=1), [str(i) for i in range(classes)])
    return log_loss(proba, y), report.accuracy, report.macro_f1


def _check_early_stopping(options: Mapping[str, Any]) -> None:
    unknown = sorted(set(options) - set(STOP_OPTIONS))
    if unknown:
        raise ValueError(f"early_stopping.{unknown[0]}: unknown option")
    if not options:
        return
    _check_int("early_stopping.patience", options.get("patience"), minimum=1)
    if options.get("monitor", STOP_MONITOR) not in MONITORS:
        raise ValueError(f"early_stopping.monitor: expected one of {', '.join(MONITORS)}")
    delta = options.get("min_delta", STOP_MIN_DELTA)
    if isinstance(delta, bool) or not isinstance(delta, int | float) or delta < 0:
        raise ValueError(f"early_stopping.min_delta: must be positive or zero, got {delta!r}")
    if not isinstance(options.get("restore_best", STOP_RESTORE_BEST), bool):
        raise ValueError("early_stopping.restore_best: must be a boolean")


def _check_int(key: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{key}: must be an integer of at least {minimum}, got {value!r}")
