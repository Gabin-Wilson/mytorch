import importlib
import pkgutil
from collections.abc import Callable


class UnknownComponentError(LookupError):
    pass


class Registry[T]:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def decorator(component: type[T]) -> type[T]:
            if name in self._entries:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._entries[name] = component
            return component

        return decorator

    def get(self, name: str) -> type[T]:
        try:
            return self._entries[name]
        except KeyError:
            available = ", ".join(self.names()) or "none"
            raise UnknownComponentError(
                f"unknown {self.kind} '{name}' (available: {available})"
            ) from None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))


def discover(package: str) -> None:
    module = importlib.import_module(package)
    path = getattr(module, "__path__", None)
    if path is None:
        raise ValueError(f"'{package}' is not a package")
    for info in pkgutil.iter_modules(path):
        importlib.import_module(f"{package}.{info.name}")
