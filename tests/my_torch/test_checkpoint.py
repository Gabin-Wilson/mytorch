from pathlib import Path

import numpy as np
import pytest

from my_torch.checkpoint import (
    CheckpointError,
    group,
    load_checkpoint,
    read_meta,
    save_checkpoint,
)


def test_meta_and_arrays_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.npz"
    arrays = {"weights/0.dense.W": np.arange(6, dtype=np.float32).reshape(2, 3)}
    save_checkpoint(path, {"logs": [{"epoch": 1}], "big": 2**100}, arrays)
    meta, loaded = load_checkpoint(path)
    assert meta == {"logs": [{"epoch": 1}], "big": 2**100}
    assert np.array_equal(loaded["weights/0.dense.W"], arrays["weights/0.dense.W"])
    assert loaded["weights/0.dense.W"].dtype == np.float32
    assert read_meta(path) == meta
    assert sorted(item.name for item in tmp_path.iterdir()) == ["checkpoint.npz"]


def test_a_new_save_replaces_the_previous_one(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.npz"
    save_checkpoint(path, {"epoch": 1}, {"a": np.zeros(2)})
    save_checkpoint(path, {"epoch": 2}, {"a": np.ones(2)})
    meta, arrays = load_checkpoint(path)
    assert meta == {"epoch": 2}
    assert np.array_equal(arrays["a"], np.ones(2))


def test_group_strips_the_prefix() -> None:
    arrays = {"best/0.W": np.zeros(1), "weights/0.W": np.ones(1), "best/1.b": np.ones(1)}
    assert sorted(group(arrays, "best")) == ["0.W", "1.b"]
    assert group(arrays, "optimizer") == {}


def test_meta_is_a_reserved_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reserved"):
        save_checkpoint(tmp_path / "c.npz", {}, {"meta": np.zeros(1)})


def test_unreadable_files_are_refused(tmp_path: Path) -> None:
    text = tmp_path / "text.npz"
    text.write_text("not a checkpoint")
    other = tmp_path / "other.npz"
    np.savez(other, meta=np.array('{"format": 99}'))
    absent = tmp_path / "absent.npz"
    for path in (text, other, absent):
        with pytest.raises(CheckpointError, match=path.name):
            load_checkpoint(path)
    with pytest.raises(CheckpointError, match="format"):
        read_meta(other)
