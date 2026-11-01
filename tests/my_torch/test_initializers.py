import numpy as np
import pytest

from my_torch.initializers import INITIALIZERS, make_initializer

SHAPE = (500, 300)
FAN_IN, FAN_OUT = SHAPE
# Relative gap allowed between the sample variance of 150 000 weights and the formula.
VARIANCE_TOLERANCE = 0.03

EXPECTED_VARIANCE = {
    "xavier_uniform": 2 / (FAN_IN + FAN_OUT),
    "xavier_normal": 2 / (FAN_IN + FAN_OUT),
    "he_uniform": 2 / FAN_IN,
    "he_normal": 2 / FAN_IN,
    "lecun_uniform": 1 / FAN_IN,
    "lecun_normal": 1 / FAN_IN,
    "normal": 0.01**2,
    "uniform": 0.05**2 / 3,
}


def sample(name: str, seed: int = 0) -> np.ndarray:
    return make_initializer(name)(SHAPE, FAN_IN, FAN_OUT, np.random.default_rng(seed))


def test_all_initializers_of_the_plan_are_registered() -> None:
    assert set(INITIALIZERS.names()) == {*EXPECTED_VARIANCE, "zeros"}
    for name in INITIALIZERS.names():
        assert INITIALIZERS.get(name).kind == name


@pytest.mark.parametrize("name", sorted(EXPECTED_VARIANCE))
def test_variance_matches_the_formula(name: str) -> None:
    weights = sample(name)
    assert weights.dtype == np.float32
    assert weights.shape == SHAPE
    assert abs(weights.mean()) < 0.02 * np.sqrt(EXPECTED_VARIANCE[name])
    assert weights.var() == pytest.approx(EXPECTED_VARIANCE[name], rel=VARIANCE_TOLERANCE)


@pytest.mark.parametrize("name", ["xavier_uniform", "he_uniform", "lecun_uniform", "uniform"])
def test_uniform_initializers_stay_within_their_limit(name: str) -> None:
    limit = np.sqrt(3 * EXPECTED_VARIANCE[name])
    assert np.abs(sample(name)).max() <= limit + 1e-7


def test_zeros() -> None:
    assert not sample("zeros").any()


def test_same_seed_same_weights() -> None:
    np.testing.assert_array_equal(sample("he_normal", 3), sample("he_normal", 3))
    assert not np.array_equal(sample("he_normal", 3), sample("he_normal", 4))


def test_parameters_through_a_table() -> None:
    weights = make_initializer({"type": "normal", "std": 0.5})(
        SHAPE, FAN_IN, FAN_OUT, np.random.default_rng(0)
    )
    assert weights.std() == pytest.approx(0.5, rel=VARIANCE_TOLERANCE)
    limit = make_initializer({"type": "uniform", "limit": 0.2})(
        SHAPE, FAN_IN, FAN_OUT, np.random.default_rng(0)
    )
    assert np.abs(limit).max() <= 0.2
