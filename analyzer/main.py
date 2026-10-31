import sys
import traceback
from collections.abc import Sequence

from analyzer.cli import HELP, SYNOPSIS, Command, check_files, parse_args
from analyzer.constants import EXIT_ERROR, EXIT_SUCCESS, PROGRAM_NAME
from analyzer.errors import AnalyzerError, UsageError


def main(argv: Sequence[str]) -> int:
    try:
        run(parse_args(argv))
    except UsageError as error:
        report(f"{error}\nUSAGE: {SYNOPSIS}")
        return EXIT_ERROR
    except (AnalyzerError, OSError) as error:
        report(str(error))
        return EXIT_ERROR
    except Exception as error:
        report(f"unexpected error: {error!r}")
        traceback.print_exc()
        return EXIT_ERROR
    return EXIT_SUCCESS


def run(command: Command) -> None:
    if command.mode == "help":
        print(HELP, end="")
        return
    check_files(command)
    if command.mode == "train":
        train(command)
    else:
        predict(command)


def train(command: Command) -> None:
    pass


def predict(command: Command) -> None:
    pass


def report(message: str) -> None:
    print(f"{PROGRAM_NAME}: {message}", file=sys.stderr)
