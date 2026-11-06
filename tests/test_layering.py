import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STDLIB = frozenset(sys.stdlib_module_names)
ALLOWED = {
    "my_torch": STDLIB | {"numpy", "my_torch"},
    "analyzer": STDLIB | {"numpy", "my_torch", "analyzer"},
    "tools": STDLIB | {"numpy", "matplotlib", "chess", "my_torch", "analyzer", "tools"},
    "entrypoints": STDLIB | {"numpy", "my_torch", "analyzer"},
}
# Optional GPU library, imported by the backend module only, and only when asked for.
OPTIONAL = {"my_torch/backend.py": {"cupy"}}


def imported_roots(source: str) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def violations(source: str, layer: str) -> set[str]:
    return imported_roots(source) - ALLOWED[layer]


SOURCES = [(layer, path) for layer in ALLOWED for path in sorted((ROOT / layer).rglob("*.py"))]


@pytest.mark.parametrize(
    ("layer", "path"), SOURCES, ids=[str(path.relative_to(ROOT)) for _, path in SOURCES]
)
def test_imports_respect_layering(layer: str, path: Path) -> None:
    optional = OPTIONAL.get(path.relative_to(ROOT).as_posix(), set())
    assert violations(path.read_text(), layer) - optional == set()


@pytest.mark.parametrize(
    ("layer", "source"),
    [
        ("my_torch", "import analyzer"),
        ("my_torch", "from analyzer.fen import parse_fen"),
        ("my_torch", "from tools.data import extract"),
        ("my_torch", "import matplotlib.pyplot as plt"),
        ("my_torch", "def load():\n    import chess\n"),
        ("my_torch", "import cupy"),
        ("analyzer", "import cupy"),
        ("analyzer", "from tools import bench"),
        ("analyzer", "import chess"),
        ("entrypoints", "import tools.bench"),
    ],
)
def test_forbidden_imports_are_detected(layer: str, source: str) -> None:
    assert violations(source, layer)


def test_allowed_and_relative_imports_pass() -> None:
    source = "import json\nimport numpy as np\nfrom . import base\nfrom my_torch import registry\n"
    assert violations(source, "my_torch") == set()
