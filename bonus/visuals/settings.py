import sys
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from analyzer.errors import AnalyzerError
from analyzer.fen import FenError
from my_torch.serialization import NetworkFileError
from tools.data.extract import EXIT_ERROR

CONFIG_FILE = Path("bonus/config.toml")
SECTIONS = ("paths", "mistakes", "parity", "progression")


class SettingsError(Exception):
    pass


def load_settings(path: Path = CONFIG_FILE) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            settings = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SettingsError(f"{path}: {error}") from None
    missing = [section for section in SECTIONS if section not in settings]
    if missing:
        raise SettingsError(f"{path}: missing sections {missing}")
    return settings


def require(table: Mapping[str, Any], key: str, kind: type, where: str) -> Any:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, kind):
        raise SettingsError(f"{where}.{key} must be a {kind.__name__}, got {value!r}")
    return value


def run(command: Callable[[dict[str, Any]], None]) -> int:
    try:
        command(load_settings())
    except (SettingsError, AnalyzerError, FenError, NetworkFileError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0
