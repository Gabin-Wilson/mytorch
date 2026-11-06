from types import ModuleType
from typing import Any

import numpy as np

from my_torch.defaults import BACKENDS, DEFAULT_BACKEND

# Library the networks built from now on compute with. Only use() changes it, so a program that
# never calls it (the analyzer) always computes with numpy.
_active = {"name": DEFAULT_BACKEND}


def use(name: str) -> None:
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}, expected one of {', '.join(BACKENDS)}")
    _module(name)
    _active["name"] = name


def active() -> str:
    return _active["name"]


def xp() -> ModuleType:
    return _module(active())


def to_host(array: Any) -> np.ndarray:
    if isinstance(array, np.ndarray | np.generic):
        return np.asarray(array)
    return _module("cupy").asnumpy(array)


def array_module(array: Any) -> ModuleType:
    return np if isinstance(array, np.ndarray | np.generic) else _module("cupy")


def _module(name: str) -> ModuleType:
    if name == "numpy":
        return np
    try:
        import cupy
    except ImportError as error:
        raise ValueError(f"backend {name!r} needs the optional cupy package: {error}") from None
    return cupy
