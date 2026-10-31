from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from analyzer.errors import AnalyzerError, UsageError

type Mode = Literal["predict", "train", "help"]

HELP_FLAGS = ("--help", "-h")
MODE_FLAGS: dict[str, Mode] = {"--predict": "predict", "--train": "train"}
SAVE_FLAG = "--save"
# The subject's usage puts the mode in brackets: without one, the analyzer predicts.
DEFAULT_MODE: Mode = "predict"

SYNOPSIS = "./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE"
HELP = f"""USAGE
        {SYNOPSIS}

DESCRIPTION
        --train        Launch the neural network in training mode. Each chessboard in FILE must \
contain inputs to send to the neural network in FEN notation and the expected output separated by \
space. If specified, the newly trained neural network will be saved in SAVEFILE. Otherwise, it \
will be saved in the original LOADFILE.

        --predict      Launch the neural network in prediction mode. Each chessboard in FILE must \
contain inputs to send to the neural network in FEN notation, and optionally an expected output.

        --save         Save neural network into SAVEFILE. Only works in train mode.

        LOADFILE       File containing an artificial neural network
        CHESSFILE      File containing chessboards
"""


@dataclass(frozen=True)
class Command:
    mode: Mode
    load: Path
    chess: Path
    save: Path | None


def parse_args(argv: Sequence[str]) -> Command:
    if len(argv) == 1 and argv[0] in HELP_FLAGS:
        return Command("help", Path(), Path(), None)
    modes, save, files = _scan(argv)
    mode = _select_mode(modes)
    if save is not None and mode != "train":
        raise UsageError(f"{SAVE_FLAG} only works with --train")
    if len(files) != 2:
        raise UsageError(f"expected LOADFILE and CHESSFILE, got {len(files)} file argument(s)")
    return Command(mode, Path(files[0]), Path(files[1]), save)


def check_files(command: Command) -> None:
    for role, path in (("LOADFILE", command.load), ("CHESSFILE", command.chess)):
        if not path.is_file():
            raise AnalyzerError(f"{role} '{path}' is not an existing file")
    if command.save is None:
        return
    if command.save.is_dir():
        raise AnalyzerError(f"SAVEFILE '{command.save}' is a directory")
    if not command.save.parent.is_dir():
        raise AnalyzerError(f"directory of SAVEFILE '{command.save}' does not exist")


def _scan(argv: Sequence[str]) -> tuple[list[Mode], Path | None, list[str]]:
    modes: list[Mode] = []
    save: Path | None = None
    files: list[str] = []
    args = iter(argv)
    for arg in args:
        if arg in MODE_FLAGS:
            modes.append(MODE_FLAGS[arg])
        elif arg == SAVE_FLAG:
            if save is not None:
                raise UsageError(f"{SAVE_FLAG} given more than once")
            value = next(args, None)
            if value is None or value.startswith("-"):
                raise UsageError(f"{SAVE_FLAG} expects a SAVEFILE")
            save = Path(value)
        elif arg in HELP_FLAGS:
            raise UsageError(f"{arg} must be used alone")
        elif arg.startswith("-"):
            raise UsageError(f"unknown option '{arg}'")
        else:
            files.append(arg)
    return modes, save, files


def _select_mode(modes: list[Mode]) -> Mode:
    if not modes:
        return DEFAULT_MODE
    if len(set(modes)) > 1:
        raise UsageError("--predict and --train cannot be used together")
    if len(modes) > 1:
        raise UsageError(f"--{modes[0]} given more than once")
    return modes[0]
