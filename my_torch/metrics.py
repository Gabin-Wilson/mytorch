from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from my_torch.defaults import PROBA_FLOOR


@dataclass(frozen=True)
class ClassStats:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class Report:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: Mapping[str, ClassStats]
    confusion: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "per_class": {
                name: {
                    "precision": stats.precision,
                    "recall": stats.recall,
                    "f1": stats.f1,
                    "support": stats.support,
                }
                for name, stats in self.per_class.items()
            },
            "confusion": self.confusion.tolist(),
        }


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _check_pair(y_true, y_pred)
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    _check_pair(y_true, y_pred)
    true, pred = np.asarray(y_true, np.int64), np.asarray(y_pred, np.int64)
    if ((true < 0) | (true >= n_classes) | (pred < 0) | (pred >= n_classes)).any():
        raise ValueError(f"class indices must be in [0, {n_classes})")
    counts = np.bincount(true * n_classes + pred, minlength=n_classes * n_classes)
    return counts.reshape(n_classes, n_classes)


def classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]
) -> Report:
    confusion = confusion_matrix(y_true, y_pred, len(class_names))
    hits = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = _ratio(hits, predicted)
    recall = _ratio(hits, support)
    f1 = _ratio(2 * precision * recall, precision + recall)
    # A class absent from both the labels and the predictions says nothing about the model.
    seen = (support > 0) | (predicted > 0)
    per_class = {
        name: ClassStats(float(precision[i]), float(recall[i]), float(f1[i]), int(support[i]))
        for i, name in enumerate(class_names)
    }
    return Report(
        accuracy=float(hits.sum() / confusion.sum()),
        macro_f1=float(f1[seen].mean()),
        weighted_f1=float((f1 * support).sum() / support.sum()),
        per_class=per_class,
        confusion=confusion,
    )


def log_loss(proba: np.ndarray, y_true: np.ndarray) -> float:
    _check_pair(proba, y_true)
    picked = np.asarray(proba)[np.arange(len(y_true)), np.asarray(y_true)]
    return float(-np.mean(np.log(np.maximum(picked, PROBA_FLOOR))))


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros(len(numerator)), where=denominator > 0)


def _check_pair(first: np.ndarray, second: np.ndarray) -> None:
    if len(first) != len(second):
        raise ValueError(f"length mismatch: {len(first)} and {len(second)}")
    if len(first) == 0:
        raise ValueError("metrics need at least one sample")
