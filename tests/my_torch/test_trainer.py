import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import my_torch
from my_torch import trainer
from my_torch.checkpoint import CheckpointError
from my_torch.network import Network, build_network
from my_torch.trainer import Callback, EpochLog, TrainConfig, fit, resolve_loss

BLOBS = 3
TRAINING = {
    "epochs": 15,
    "batch_size": 32,
    "seed": 1,
    "optimizer": {"type": "adam", "lr": 0.01},
}


def blobs(rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, BLOBS, rows)
    centers = np.array([[0, 4], [4, 0], [-4, -4]])
    return (centers[y] + rng.normal(size=(rows, 2))).astype(np.float32), y


def network(seed: int = 0, hidden: int = 16) -> Network:
    spec = {
        "input": 2,
        "layers": [
            {"type": "dense", "units": hidden, "activation": "relu"},
            {"type": "dropout", "rate": 0.1},
            {"type": "dense", "units": BLOBS},
        ],
    }
    return build_network(spec, np.random.default_rng(seed), {})


def config(**changes: Any) -> TrainConfig:
    return TrainConfig.from_dict({**TRAINING, **changes})


def without_time(logs: tuple[EpochLog, ...]) -> list[EpochLog]:
    return [replace(log, seconds=0.0) for log in logs]


def test_toy_problem_is_learned() -> None:
    net = network()
    history = fit(net, blobs(600, 1), blobs(200, 2), config())
    assert len(history.epochs) == 15
    assert history.epochs[-1].val_accuracy >= 0.97
    assert history.epochs[-1].val_loss < history.epochs[0].val_loss
    assert history.epochs[-1].train_loss < history.epochs[0].train_loss
    assert 0 < history.epochs[-1].val_macro_f1 <= 1
    assert not history.stopped_early


def test_xor_reaches_full_accuracy() -> None:
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 8, dtype=np.float32)
    y = np.array([0, 1, 1, 0] * 8)
    spec = {
        "input": 2,
        "layers": [
            {"type": "dense", "units": 8, "activation": "tanh"},
            {"type": "dense", "units": 2},
        ],
    }
    net = build_network(spec, np.random.default_rng(0), {})
    fit(net, (x, y), None, config(epochs=60, batch_size=4, optimizer={"type": "adam", "lr": 0.05}))
    np.testing.assert_array_equal(net.predict(x[:4]), [0, 1, 1, 0])


def test_same_seed_same_history_other_seed_other_history() -> None:
    data, val = blobs(300, 1), blobs(100, 2)
    first = fit(network(), data, val, config(epochs=4))
    second = fit(network(), data, val, config(epochs=4))
    other = fit(network(), data, val, config(epochs=4, seed=2))
    assert without_time(first.epochs) == without_time(second.epochs)
    assert without_time(first.epochs) != without_time(other.epochs)


def test_early_stopping_restores_the_best_weights() -> None:
    rng = np.random.default_rng(0)
    # Random labels: the network can only memorize, so the validation loss soon goes up.
    x = rng.normal(size=(200, 2)).astype(np.float32)
    train, val = (x, rng.integers(0, BLOBS, 200)), (x[:100] + 0.5, rng.integers(0, BLOBS, 100))
    stopping = {"monitor": "val_loss", "patience": 3, "restore_best": True}
    net = network(hidden=128)
    cfg = config(epochs=200, optimizer={"type": "adam", "lr": 0.05}, early_stopping=stopping)
    history = fit(net, train, val, cfg)
    assert history.stopped_early
    assert len(history.epochs) == history.best_epoch + 3
    best = history.epochs[history.best_epoch - 1]
    assert best.val_loss == min(log.val_loss for log in history.epochs)
    assert trainer.log_loss(net.predict_proba(val[0]), val[1]) == pytest.approx(best.val_loss)


def test_without_early_stopping_the_last_weights_are_kept() -> None:
    net = network()
    history = fit(net, blobs(300, 1), blobs(100, 2), config(epochs=3))
    last = history.epochs[-1]
    val = blobs(100, 2)
    assert trainer.log_loss(net.predict_proba(val[0]), val[1]) == pytest.approx(last.val_loss)
    assert 1 <= history.best_epoch <= 3


def test_without_validation_the_training_loss_is_monitored() -> None:
    logs: list[EpochLog] = []
    stopping = {"monitor": "val_accuracy", "patience": 2}
    history = fit(
        network(), blobs(200, 1), None, config(epochs=3, early_stopping=stopping), [logs.append]
    )
    assert [log.epoch for log in logs] == [1, 2, 3]
    assert logs == list(history.epochs)
    assert all(log.val_loss is log.val_accuracy is log.val_macro_f1 is None for log in logs)
    empty_val = (np.empty((0, 2), np.float32), np.empty(0, np.int64))
    assert fit(network(), blobs(50, 1), empty_val, config(epochs=1)).epochs[0].val_loss is None


def test_the_schedule_sets_the_learning_rate() -> None:
    schedule = {"type": "step", "every": 2, "factor": 0.5}
    history = fit(network(), blobs(100, 1), None, config(epochs=5, schedule=schedule))
    assert [log.lr for log in history.epochs] == pytest.approx([0.01, 0.01, 0.005, 0.005, 0.0025])


def test_balanced_class_weights() -> None:
    y = np.array([0] * 90 + [1] * 10)
    resolved = resolve_loss({"type": "softmax_cross_entropy", "class_weights": "balanced"}, y, 3)
    np.testing.assert_allclose(resolved["class_weights"], [100 / 180, 100 / 20, 0])
    assert "class_weights" not in resolve_loss({"type": "mse", "class_weights": "none"}, y, 3)
    listed = resolve_loss({"type": "softmax_cross_entropy", "class_weights": [1, 2, 3]}, y, 3)
    assert listed["class_weights"] == [1, 2, 3]
    with pytest.raises(ValueError, match="2 values for 3 classes"):
        resolve_loss({"type": "softmax_cross_entropy", "class_weights": [1, 2]}, y, 3)


def test_balanced_weights_reach_the_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    original = trainer.make_loss

    def spy(spec: dict[str, Any]) -> Any:
        seen.append(spec)
        return original(spec)

    monkeypatch.setattr(trainer, "make_loss", spy)
    x, y = blobs(90, 1)
    loss = {"type": "softmax_cross_entropy", "class_weights": "balanced"}
    fit(network(), (x, y), None, config(epochs=1, loss=loss))
    counts = np.bincount(y, minlength=BLOBS)
    np.testing.assert_allclose(seen[0]["class_weights"], 90 / (BLOBS * counts))


def test_history_to_dict_is_json() -> None:
    history = fit(network(), blobs(60, 1), blobs(30, 2), config(epochs=2))
    data = json.loads(json.dumps(history.to_dict()))
    assert data["best_epoch"] == history.best_epoch
    assert data["epochs"][1]["epoch"] == 2
    assert set(data["epochs"][0]) == {
        "epoch",
        "lr",
        "seconds",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
    }


def test_empty_training_set() -> None:
    with pytest.raises(ValueError, match="empty"):
        fit(network(), (np.empty((0, 2), np.float32), np.empty(0, np.int64)), None, config())


@pytest.mark.parametrize(
    ("stopping", "message"),
    [
        ({"patience": 0}, "early_stopping.patience"),
        ({"monitor": "val_loss"}, "early_stopping.patience"),
        ({"patience": 2, "monitor": "loss"}, "early_stopping.monitor"),
        ({"patience": 2, "min_delta": -1}, "early_stopping.min_delta"),
        ({"patience": 2, "restore_best": "yes"}, "early_stopping.restore_best"),
        ({"patience": 2, "delay": 1}, "early_stopping.delay: unknown option"),
    ],
)
def test_early_stopping_options_are_checked(stopping: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config(early_stopping=stopping)


def test_public_api() -> None:
    assert my_torch.fit is fit
    assert my_torch.TrainConfig is TrainConfig
    assert {"load", "save", "build_network", "load_config", "classification_report"} <= set(
        my_torch.__all__
    )


def test_a_metric_to_maximize_can_be_monitored() -> None:
    stopping = {"monitor": "val_accuracy", "patience": 2, "min_delta": 0.001}
    history = fit(
        network(), blobs(300, 1), blobs(100, 2), config(epochs=12, early_stopping=stopping)
    )
    accuracies = [log.val_accuracy for log in history.epochs]
    assert history.epochs[history.best_epoch - 1].val_accuracy == max(accuracies)


class StopTrainingError(Exception):
    pass


def interrupt_at(epoch: int) -> Callback:
    def stop(log: EpochLog) -> None:
        if log.epoch == epoch:
            raise StopTrainingError

    return stop


def same_weights(first: Network, second: Network) -> bool:
    other = second.get_weights()
    return all(np.array_equal(value, other[name]) for name, value in first.get_weights().items())


@pytest.mark.parametrize("stop_at", [1, 4, 7])
def test_a_resumed_training_ends_as_an_uninterrupted_one(tmp_path: Path, stop_at: int) -> None:
    cfg = config(epochs=10, schedule={"type": "plateau"}, early_stopping={"patience": 3})
    train, val = blobs(300, 1), blobs(100, 2)
    straight = network()
    expected = fit(straight, train, val, cfg)
    path = tmp_path / "checkpoint.npz"
    with pytest.raises(StopTrainingError):
        fit(network(), train, val, cfg, [interrupt_at(stop_at)], checkpoint=path)
    resumed = network()
    seen: list[EpochLog] = []
    history = fit(resumed, train, val, cfg, [seen.append], checkpoint=path)
    assert without_time(history.epochs) == without_time(expected.epochs)
    assert (history.best_epoch, history.stopped_early) == (
        expected.best_epoch,
        expected.stopped_early,
    )
    assert [log.epoch for log in seen] == list(range(stop_at, len(expected.epochs) + 1))
    assert same_weights(straight, resumed)


def test_a_finished_checkpoint_is_not_trained_again(tmp_path: Path) -> None:
    cfg = config(epochs=6, early_stopping={"patience": 2})
    path = tmp_path / "checkpoint.npz"
    first = network()
    expected = fit(first, blobs(200, 1), blobs(100, 2), cfg, checkpoint=path)
    seen: list[EpochLog] = []
    again = network(seed=3)
    history = fit(again, blobs(200, 1), blobs(100, 2), cfg, [seen.append], checkpoint=path)
    assert seen == []
    assert history == expected
    assert same_weights(first, again)


def test_a_checkpoint_of_another_training_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.npz"
    fit(network(), blobs(100, 1), None, config(epochs=2), checkpoint=path)
    with pytest.raises(CheckpointError, match="another training"):
        fit(network(), blobs(100, 1), None, config(epochs=3), checkpoint=path)
    with pytest.raises(CheckpointError, match="another training"):
        fit(network(hidden=8), blobs(100, 1), None, config(epochs=2), checkpoint=path)
