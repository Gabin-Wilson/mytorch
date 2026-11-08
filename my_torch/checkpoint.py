import json
import os
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from my_torch.defaults import CHECKPOINT_FORMAT

META = "meta"


class CheckpointError(ValueError):
    pass


def save_checkpoint(
    path: str | Path, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray]
) -> None:
    path = Path(path)
    if META in arrays:
        raise ValueError(f"'{META}' is reserved in a checkpoint")
    header = json.dumps({"format": CHECKPOINT_FORMAT, **meta})
    data = {META: np.array(header), **{name: np.asarray(value) for name, value in arrays.items()}}
    # Written beside the target and then renamed, so an interruption never leaves half a file.
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as handle:
        np.savez(handle, **data)
    os.replace(partial, path)


def load_checkpoint(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    return _read(path, with_arrays=True)


def read_meta(path: str | Path) -> dict[str, Any]:
    return _read(path, with_arrays=False)[0]


def group(arrays: Mapping[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    start = f"{prefix}/"
    return {name[len(start) :]: value for name, value in arrays.items() if name.startswith(start)}


def _read(path: str | Path, with_arrays: bool) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data[META].item())
            names = [name for name in data.files if name != META] if with_arrays else []
            arrays = {name: data[name] for name in names}
    except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile) as error:
        raise CheckpointError(f"{path}: unreadable checkpoint ({error})") from None
    if not isinstance(meta, dict) or meta.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path}: not a checkpoint of format {CHECKPOINT_FORMAT}")
    return {key: value for key, value in meta.items() if key != "format"}, arrays
