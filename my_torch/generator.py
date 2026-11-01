import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from my_torch.config import ConfigError, NetworkConfig, load_config
from my_torch.network import build_network
from my_torch.serialization import save

PROGRAM_NAME = "my_torch_generator"
EXIT_SUCCESS = 0
EXIT_ERROR = 84
HELP_FLAGS = ("--help", "-h")
SYNOPSIS = "./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]"
HELP = f"""USAGE
        {SYNOPSIS}

DESCRIPTION
        config_file_i  Configuration file containing description of a neural network we want to \
generate.
        nb_i           Number of neural networks to generate based on the configuration file.
"""


class UsageError(Exception):
    pass


def main(argv: Sequence[str]) -> int:
    if len(argv) == 1 and argv[0] in HELP_FLAGS:
        print(HELP, end="")
        return EXIT_SUCCESS
    try:
        requests = [(path, load_config(path), count) for path, count in parse_args(argv)]
        for path, config, count in requests:
            generate(path, config, count, Path.cwd())
    except UsageError as error:
        report(f"{error}\nUSAGE: {SYNOPSIS}")
        return EXIT_ERROR
    except (ConfigError, OSError) as error:
        report(str(error))
        return EXIT_ERROR
    except Exception as error:
        report(f"unexpected error: {error!r}")
        traceback.print_exc()
        return EXIT_ERROR
    return EXIT_SUCCESS


def parse_args(argv: Sequence[str]) -> list[tuple[Path, int]]:
    if not argv or len(argv) % 2:
        raise UsageError("expected pairs of config_file and nb")
    pairs = []
    for path, count in zip(argv[::2], argv[1::2], strict=True):
        if path in HELP_FLAGS or count in HELP_FLAGS:
            raise UsageError("--help must be used alone")
        if not (count.isascii() and count.isdigit()) or int(count) <= 0:
            raise UsageError(f"nb must be a positive integer, got '{count}'")
        pairs.append((Path(path), int(count)))
    return pairs


def generate(path: Path, config: NetworkConfig, count: int, directory: Path) -> list[Path]:
    outputs = []
    for index in range(1, count + 1):
        seed = config.training.seed + index
        network = build_network(config.network, np.random.default_rng(seed), config.metadata)
        output = directory / f"{path.stem}_{index}.nn"
        save(output, network, config.training, seed=seed)
        outputs.append(output)
    return outputs


def report(message: str) -> None:
    print(f"{PROGRAM_NAME}: {message}", file=sys.stderr)
