import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

import analyzer
from analyzer.chessfile import read_chessfile
from analyzer.constants import DEFAULT_AUGMENT, DEFAULT_RESAMPLE
from analyzer.data import prepare_eval_data, prepare_training_data
from tools.data.extract import sha256_of

CACHE_DIR = Path("data/cache")
# Metadata entries that change the prepared matrices, with their default value.
TRAINING_METADATA = {
    "encoder": None,
    "labels": None,
    "augment": DEFAULT_AUGMENT,
    "resample": DEFAULT_RESAMPLE,
}
EVAL_METADATA = {"encoder": None, "labels": None}
# Binary features are stored as uint8 and compressed: the one-hot train split fits in 14 MB.
COMPACT_DTYPE = np.uint8


def training_data(
    split_file: Path, metadata: Mapping[str, Any], seed: int, cache_dir: Path = CACHE_DIR
) -> tuple[np.ndarray, np.ndarray]:
    return _cached("train", split_file, metadata, seed, cache_dir)


def eval_data(
    split_file: Path, metadata: Mapping[str, Any], cache_dir: Path = CACHE_DIR
) -> tuple[np.ndarray, np.ndarray]:
    return _cached("eval", split_file, metadata, None, cache_dir)


def cache_key(kind: str, split_sha: str, metadata: Mapping[str, Any], seed: int | None) -> str:
    relevant = TRAINING_METADATA if kind == "train" else EVAL_METADATA
    canonical = {name: metadata.get(name, default) for name, default in relevant.items()}
    fields = {
        "kind": kind,
        "split": split_sha,
        "metadata": canonical,
        "seed": seed,
        "code": code_fingerprint(),
    }
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def code_fingerprint() -> str:
    root = Path(analyzer.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _cached(
    kind: str, split_file: Path, metadata: Mapping[str, Any], seed: int | None, cache_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    path = cache_dir / f"{cache_key(kind, sha256_of(split_file), metadata, seed)}.npz"
    if path.is_file():
        return _load(path)
    entries = read_chessfile(split_file, require_label=True)
    if seed is None:
        features, labels = prepare_eval_data(entries, metadata)
    else:
        features, labels = prepare_training_data(entries, metadata, seed)
    _save(path, features, labels)
    return features, labels


def _save(path: Path, features: np.ndarray, labels: np.ndarray) -> None:
    compact = features.astype(COMPACT_DTYPE)
    stored = compact if np.array_equal(compact, features) else features
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez_compressed(
                stream, features=stored, labels=labels, dtype=np.array(features.dtype.str)
            )
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as archive:
        dtype = np.dtype(str(archive["dtype"]))
        return archive["features"].astype(dtype), archive["labels"]
