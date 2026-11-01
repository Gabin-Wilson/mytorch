import numpy as np
import pytest
from gradcheck import assert_gradient

from my_torch.losses import LOSSES, SoftmaxCrossEntropy, make_loss, softmax

Y = np.array([0, 2, 1, 2])


def logits(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(4, 3))


def test_losses_are_registered() -> None:
    assert LOSSES.names() == ("mse", "softmax_cross_entropy")


def test_uniform_logits_cost_log_of_the_class_count() -> None:
    loss = SoftmaxCrossEntropy()
    assert loss.forward(np.zeros((4, 3)), Y) == pytest.approx(np.log(3))


def test_value_by_hand() -> None:
    x = np.array([[2.0, 1.0, 0.0]])
    expected = -np.log(np.exp(1.0) / np.exp([2.0, 1.0, 0.0]).sum())
    assert SoftmaxCrossEntropy().forward(x, np.array([1])) == pytest.approx(expected)


def test_stable_with_huge_logits() -> None:
    x = np.array([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0]], dtype=np.float32)
    loss = SoftmaxCrossEntropy()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert loss.forward(x, np.array([0, 1])) == pytest.approx(0.0)
        assert loss.forward(x, np.array([1, 0])) == pytest.approx(2000.0)
        grad = loss.backward()
    assert grad.dtype == np.float32
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(softmax(x), [[1, 0, 0], [0, 1, 0]], atol=1e-7)


def test_class_weights_give_a_weighted_mean() -> None:
    x = logits()
    per_sample = [SoftmaxCrossEntropy().forward(x[i : i + 1], Y[i : i + 1]) for i in range(4)]
    weights = np.array([1.0, 3.0, 0.5])
    expected = np.average(per_sample, weights=weights[Y])
    assert SoftmaxCrossEntropy(weights).forward(x, Y) == pytest.approx(expected)


def test_label_smoothing_target() -> None:
    x = np.zeros((1, 4))
    x[0, 0] = 5.0
    smoothing = 0.2
    loss = SoftmaxCrossEntropy(label_smoothing=smoothing)
    log_probs = np.log(softmax(x))[0]
    target = np.array([0.85, 0.05, 0.05, 0.05])
    assert target.sum() == pytest.approx(1.0)
    assert loss.forward(x, np.array([0])) == pytest.approx(-(target * log_probs).sum())


@pytest.mark.parametrize(
    "loss",
    [
        SoftmaxCrossEntropy(),
        SoftmaxCrossEntropy(class_weights=[0.5, 2.0, 1.0], label_smoothing=0.1),
        make_loss({"type": "mse"}),
    ],
    ids=["cross-entropy", "weighted-smoothed", "mse"],
)
def test_gradients_match_finite_differences(loss: SoftmaxCrossEntropy) -> None:
    x = logits(1)
    loss.forward(x, Y)
    analytic = loss.backward().copy()
    assert_gradient(analytic, lambda: loss.forward(x, Y), x)


def test_mse_accepts_targets_or_class_indices() -> None:
    loss = make_loss({"type": "mse"})
    x = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert loss.forward(x, np.array([[1.0, 0.0], [0.0, 2.0]])) == pytest.approx(1.0)
    assert loss.forward(x, np.array([0, 1])) == pytest.approx(0.25)


def test_make_loss_passes_options() -> None:
    loss = make_loss({"type": "softmax_cross_entropy", "label_smoothing": 0.1})
    assert isinstance(loss, SoftmaxCrossEntropy)
    assert loss.label_smoothing == 0.1


def test_invalid_smoothing_and_early_backward() -> None:
    with pytest.raises(ValueError, match="label_smoothing"):
        SoftmaxCrossEntropy(label_smoothing=1.0)
    for name in LOSSES.names():
        with pytest.raises(RuntimeError, match="before forward"):
            make_loss({"type": name}).backward()
