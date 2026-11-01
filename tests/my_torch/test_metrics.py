import math

import numpy as np
import pytest

from my_torch.metrics import (
    ClassStats,
    accuracy,
    classification_report,
    confusion_matrix,
    log_loss,
)

NAMES = ["A", "B", "C", "D"]
Y_TRUE = np.array([0, 0, 0, 1, 1, 2, 2, 2])
Y_PRED = np.array([0, 0, 1, 1, 2, 2, 2, 0])


def test_accuracy() -> None:
    assert accuracy(Y_TRUE, Y_PRED) == 5 / 8


def test_confusion_rows_are_true_classes() -> None:
    expected = [[2, 1, 0, 0], [0, 1, 1, 0], [1, 0, 2, 0], [0, 0, 0, 0]]
    np.testing.assert_array_equal(confusion_matrix(Y_TRUE, Y_PRED, 4), expected)


def test_report_by_hand_with_an_absent_class() -> None:
    report = classification_report(Y_TRUE, Y_PRED, NAMES)
    assert report.accuracy == pytest.approx(5 / 8)
    assert report.per_class["A"].precision == pytest.approx(2 / 3)
    assert report.per_class["A"].recall == pytest.approx(2 / 3)
    assert report.per_class["B"].f1 == pytest.approx(1 / 2)
    assert report.per_class["C"].support == 3
    assert report.per_class["D"] == ClassStats(0.0, 0.0, 0.0, 0)
    # D never appears, so the macro average runs over A, B and C only.
    assert report.macro_f1 == pytest.approx(11 / 18)
    assert report.weighted_f1 == pytest.approx(5 / 8)


def test_a_predicted_class_missing_from_the_labels_counts_as_zero() -> None:
    report = classification_report(np.array([0, 0]), np.array([0, 1]), ["A", "B"])
    assert report.per_class["A"].precision == 1.0
    assert report.per_class["A"].f1 == pytest.approx(2 / 3)
    assert report.per_class["B"].precision == report.per_class["B"].f1 == 0.0
    assert report.macro_f1 == pytest.approx(1 / 3)
    assert report.weighted_f1 == pytest.approx(2 / 3)


def test_report_to_dict_is_plain_json() -> None:
    data = classification_report(Y_TRUE, Y_PRED, NAMES).to_dict()
    assert data["confusion"][0] == [2, 1, 0, 0]
    assert data["per_class"]["B"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert set(data) == {"accuracy", "macro_f1", "weighted_f1", "per_class", "confusion"}


def test_log_loss() -> None:
    proba = np.array([[0.5, 0.5], [0.9, 0.1]])
    assert log_loss(proba, np.array([0, 1])) == pytest.approx(-(math.log(0.5) + math.log(0.1)) / 2)
    assert log_loss(np.array([[1.0, 0.0]]), np.array([1])) == pytest.approx(-math.log(1e-12))


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        accuracy(np.array([0, 1]), np.array([0]))
    with pytest.raises(ValueError, match="at least one sample"):
        classification_report(np.array([]), np.array([]), NAMES)
    with pytest.raises(ValueError, match=r"class indices must be in \[0, 2\)"):
        confusion_matrix(np.array([0, 2]), np.array([0, 1]), 2)
