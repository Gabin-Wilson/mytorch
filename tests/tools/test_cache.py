from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from analyzer.errors import AnalyzerError
from tools.data import cache
from tools.data.cache import cache_key, eval_data, training_data

METADATA = {"encoder": "onehot769", "labels": "full5", "augment": [], "resample": "none"}
LINES = (
    "8/8/8/8/8/8/8/k1K5 w - - 0 1 Nothing\n"
    "8/8/8/8/8/8/8/k1K4R b - - 0 1 Check White\n"
    "8/8/8/8/8/8/8/k1K5 b - - 0 1 Nothing\n"
)


@pytest.fixture
def split_file(tmp_path: Path) -> Path:
    path = tmp_path / "train.txt"
    path.write_text(LINES)
    return path


def counting(monkeypatch: pytest.MonkeyPatch, name: str) -> list[int]:
    calls: list[int] = []
    original: Callable[..., Any] = getattr(cache, name)

    def wrapper(*args: Any) -> Any:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(cache, name, wrapper)
    return calls


def test_second_training_call_reads_the_cache(
    split_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = counting(monkeypatch, "prepare_training_data")
    first = training_data(split_file, METADATA, seed=3, cache_dir=tmp_path / "cache")
    second = training_data(split_file, METADATA, seed=3, cache_dir=tmp_path / "cache")
    assert len(calls) == 1
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)
        assert left.dtype == right.dtype
    assert second[0].dtype == np.float32 and second[1].tolist() == [0, 1, 0]
    assert [path.name for path in (tmp_path / "cache").iterdir()] == [
        f"{cache_key('train', cache.sha256_of(split_file), METADATA, 3)}.npz"
    ]


def test_second_eval_call_reads_the_cache(
    split_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = counting(monkeypatch, "prepare_eval_data")
    eval_data(split_file, METADATA, cache_dir=tmp_path / "cache")
    features, labels = eval_data(split_file, METADATA, cache_dir=tmp_path / "cache")
    assert len(calls) == 1
    assert features.shape == (3, 769) and labels.tolist() == [0, 1, 0]


@pytest.mark.parametrize(
    "change",
    [
        {"encoder": "canonical768"},
        {"labels": "canonical3"},
        {"augment": ["mirror"]},
        {"resample": "oversample"},
    ],
)
def test_any_training_option_changes_the_key(change: dict[str, Any]) -> None:
    assert cache_key("train", "s", METADATA, 1) != cache_key(
        "train", "s", {**METADATA, **change}, 1
    )


def test_split_seed_and_code_change_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    reference = cache_key("train", "s", METADATA, 1)
    assert reference != cache_key("train", "other", METADATA, 1)
    assert reference != cache_key("train", "s", METADATA, 2)
    assert reference != cache_key("eval", "s", METADATA, None)
    monkeypatch.setattr(cache, "code_fingerprint", lambda: "edited")
    assert reference != cache_key("train", "s", METADATA, 1)


def test_defaults_and_irrelevant_entries_keep_the_key() -> None:
    minimal = {"encoder": "onehot769", "labels": "full5"}
    assert cache_key("train", "s", METADATA, 1) == cache_key("train", "s", minimal, 1)
    noisy = {**METADATA, "mc_samples": 10, "augment": ["mirror"]}
    assert cache_key("eval", "s", METADATA, None) == cache_key("eval", "s", noisy, None)


def test_non_binary_features_are_stored_as_they_are(
    split_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    features = np.array([[0.5, 2.0], [1.0, -1.0]], dtype=np.float32)
    monkeypatch.setattr(cache, "prepare_eval_data", lambda *_: (features, np.array([0, 1])))
    eval_data(split_file, METADATA, cache_dir=tmp_path / "cache")
    loaded, _ = eval_data(split_file, METADATA, cache_dir=tmp_path / "cache")
    np.testing.assert_array_equal(loaded, features)
    assert loaded.dtype == np.float32


def test_failed_preparation_writes_nothing(split_file: Path, tmp_path: Path) -> None:
    with pytest.raises(AnalyzerError, match="unknown augmentation"):
        training_data(split_file, {**METADATA, "augment": ["mirror"]}, 1, tmp_path / "cache")
    assert not (tmp_path / "cache").exists() or not any((tmp_path / "cache").iterdir())
