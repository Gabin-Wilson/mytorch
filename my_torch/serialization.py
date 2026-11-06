import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from my_torch.backend import to_host
from my_torch.network import Network, build_network
from my_torch.trainer import TrainConfig

MAGIC = b"MYTORCH-NN"
FORMAT_VERSION = 1
WEIGHT_DTYPE = np.dtype("<f4")
UNTRAINED: dict[str, Any] = {"epochs": 0, "best_val_accuracy": None}
HEADER_KEYS = ("format", "network", "training", "metadata", "seed", "tensors", "trained")


class NetworkFileError(Exception):
    pass


@dataclass(frozen=True)
class LoadedNetwork:
    network: Network
    training: TrainConfig
    metadata: Mapping[str, Any]
    seed: int | None = None
    trained: Mapping[str, Any] = field(default_factory=lambda: dict(UNTRAINED))


def save(
    path: str | Path,
    network: Network,
    training: TrainConfig,
    *,
    seed: int | None = None,
    trained: Mapping[str, Any] | None = None,
) -> None:
    tensors, blobs, offset = [], [], 0
    for name, value, _ in network.parameters():
        blob = np.ascontiguousarray(to_host(value), dtype=WEIGHT_DTYPE).tobytes()
        tensors.append({"name": name, "shape": list(value.shape), "offset": offset})
        blobs.append(blob)
        offset += len(blob)
    header = {
        "format": FORMAT_VERSION,
        "network": network.spec(),
        "training": training.to_dict(),
        "metadata": network.metadata,
        "seed": seed,
        "tensors": tensors,
        "trained": dict(UNTRAINED if trained is None else trained),
    }
    content = b"%s %d\n%s\n%s" % (
        MAGIC,
        FORMAT_VERSION,
        json.dumps(header).encode(),
        b"".join(blobs),
    )
    _write_atomic(Path(path), content)


def load(path: str | Path) -> LoadedNetwork:
    content = Path(path).read_bytes()
    first, _, rest = content.partition(b"\n")
    header_line, _, data = rest.partition(b"\n")
    _check_magic(first)
    header = _parse_header(header_line)
    try:
        training = TrainConfig.from_dict(header["training"])
    except (TypeError, ValueError) as error:
        raise NetworkFileError(f"invalid training config: {error}") from None
    seed = header["seed"]
    rng = np.random.default_rng(training.seed if seed is None else seed)
    try:
        network = build_network(header["network"], rng, header["metadata"])
    except (TypeError, ValueError, AttributeError) as error:
        raise NetworkFileError(f"invalid network: {error}") from None
    network.set_weights(_read_tensors(header["tensors"], data, network))
    return LoadedNetwork(network, training, network.metadata, seed, header["trained"])


def _check_magic(line: bytes) -> None:
    magic, _, version = line.partition(b" ")
    if magic != MAGIC:
        raise NetworkFileError("not a my_torch network (missing MYTORCH-NN header)")
    if version != str(FORMAT_VERSION).encode():
        shown = version.decode(errors="replace")
        raise NetworkFileError(f"unsupported network format version '{shown}'")


def _parse_header(line: bytes) -> dict[str, Any]:
    try:
        header = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NetworkFileError(f"invalid JSON header: {error}") from None
    if not isinstance(header, dict):
        raise NetworkFileError("invalid JSON header: not an object")
    missing = [key for key in HEADER_KEYS if key not in header]
    if missing:
        raise NetworkFileError(f"header is missing {missing}")
    if header["format"] != FORMAT_VERSION:
        raise NetworkFileError(f"unsupported network format version '{header['format']}'")
    if not isinstance(header["metadata"], dict) or not isinstance(header["trained"], dict):
        raise NetworkFileError("header metadata and trained must be objects")
    if not isinstance(header["tensors"], list):
        raise NetworkFileError("header tensors must be a list")
    seed = header["seed"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise NetworkFileError(f"header seed must be a positive integer or null, got {seed!r}")
    return header


def _read_tensors(tensors: list[Any], data: bytes, network: Network) -> dict[str, np.ndarray]:
    expected = {name: value.shape for name, value, _ in network.parameters()}
    table = {entry.get("name"): entry for entry in tensors if isinstance(entry, dict)}
    size = sum(int(np.prod(shape)) for shape in expected.values()) * WEIGHT_DTYPE.itemsize
    if len(data) != size:
        raise NetworkFileError(f"weight data has {len(data)} bytes, expected {size}")
    weights = {}
    for name, shape in expected.items():
        entry = table.get(name)
        if entry is None:
            raise NetworkFileError(f"missing tensor '{name}'")
        if tuple(entry.get("shape", ())) != shape:
            raise NetworkFileError(
                f"tensor '{name}' has shape {entry.get('shape')}, expected {shape}"
            )
        offset = entry.get("offset")
        count = int(np.prod(shape))
        if not isinstance(offset, int) or not 0 <= offset <= size - count * WEIGHT_DTYPE.itemsize:
            raise NetworkFileError(f"tensor '{name}' has an invalid offset {offset!r}")
        weights[name] = np.frombuffer(data, WEIGHT_DTYPE, count, offset).reshape(shape)
    return weights


def _write_atomic(path: Path, content: bytes) -> None:
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
