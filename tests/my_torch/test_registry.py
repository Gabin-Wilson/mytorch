import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from my_torch.registry import Registry, UnknownComponentError, discover

FIXTURE_PACKAGE = "discover_fixture"


def make_registry(*names: str) -> Registry[object]:
    registry: Registry[object] = Registry("thing")
    for name in names:
        registry.register(name)(type(name.capitalize(), (), {}))
    return registry


def test_register_returns_the_component_and_get_finds_it() -> None:
    registry: Registry[object] = Registry("thing")

    @registry.register("alpha")
    class Alpha:
        pass

    assert registry.get("alpha") is Alpha


def test_names_are_sorted() -> None:
    assert make_registry("beta", "alpha", "gamma").names() == ("alpha", "beta", "gamma")


def test_unknown_name_lists_available_names() -> None:
    registry = make_registry("beta", "alpha")
    message = r"unknown thing 'gamma' \(available: alpha, beta\)"
    with pytest.raises(UnknownComponentError, match=message):
        registry.get("gamma")


def test_unknown_name_in_empty_registry() -> None:
    with pytest.raises(UnknownComponentError, match=r"\(available: none\)"):
        make_registry().get("alpha")


def test_duplicate_name_is_rejected() -> None:
    registry = make_registry("alpha")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("alpha")(type("Other", (), {}))


@pytest.fixture
def plugin_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    package = tmp_path / FIXTURE_PACKAGE
    package.mkdir()
    (package / "__init__.py").write_text(
        "from my_torch.registry import Registry\n\nREGISTRY = Registry('plugin')\n"
    )
    for name in ("first", "second"):
        (package / f"{name}.py").write_text(
            f"from {FIXTURE_PACKAGE} import REGISTRY\n\n"
            f"@REGISTRY.register('{name}')\nclass Plugin:\n    pass\n"
        )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield FIXTURE_PACKAGE
    for module in [m for m in sys.modules if m.split(".")[0] == FIXTURE_PACKAGE]:
        del sys.modules[module]


def test_discover_imports_every_module_of_a_package(plugin_package: str) -> None:
    discover(plugin_package)
    discover(plugin_package)
    assert sys.modules[plugin_package].REGISTRY.names() == ("first", "second")


def test_discover_rejects_a_plain_module() -> None:
    with pytest.raises(ValueError, match="not a package"):
        discover("my_torch.registry")
