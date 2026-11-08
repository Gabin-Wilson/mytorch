from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from analyzer.chessfile import Entry
from analyzer.encoding import ENCODERS
from analyzer.errors import AnalyzerError
from analyzer.labels import LABEL_SCHEMES
from my_torch.defaults import DTYPE
from my_torch.network import Network
from my_torch.registry import UnknownComponentError
from my_torch.serialization import LoadedNetwork, NetworkFileError, load
from my_torch.trainer import Callback, EpochLog, History, fit

type Dataset = tuple[np.ndarray, np.ndarray]


def load_network(path: Path) -> LoadedNetwork:
    try:
        loaded = load(path)
    except NetworkFileError as error:
        raise AnalyzerError(f"LOADFILE '{path}': {error}") from None
    check_compatible(loaded)
    return loaded


def check_compatible(loaded: LoadedNetwork) -> None:
    try:
        encoder = ENCODERS.get(loaded.metadata["encoder"])
        scheme = LABEL_SCHEMES.get(loaded.metadata["labels"])
    except KeyError as error:
        raise AnalyzerError(f"network metadata has no {error}") from None
    except (UnknownComponentError, TypeError) as error:
        raise AnalyzerError(f"network metadata: {error}") from None
    network = loaded.network
    if network.input_shape != (encoder.size,):
        raise AnalyzerError(
            f"network input {network.input_shape} does not match encoder"
            f" {encoder.kind} of size {encoder.size}"
        )
    outputs = network.forward(np.zeros((1, *network.input_shape), DTYPE)).shape[1:]
    if outputs != (len(scheme.classes),):
        raise AnalyzerError(
            f"network output {outputs} does not match the {len(scheme.classes)} classes"
            f" of {scheme.kind}"
        )


def split_entries(
    entries: Sequence[Entry], val_ratio: float, seed: int
) -> tuple[list[Entry], list[Entry]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, entry in enumerate(entries):
        groups[str(entry.label)].append(index)
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()
    for label in sorted(groups):
        members = groups[label]
        count = round(len(members) * val_ratio)
        chosen.update(members[i] for i in rng.permutation(len(members))[:count])
    train = [entry for index, entry in enumerate(entries) if index not in chosen]
    val = [entry for index, entry in enumerate(entries) if index in chosen]
    return train, val


def train_network(
    loaded: LoadedNetwork,
    train: Dataset,
    val: Dataset | None,
    callbacks: Sequence[Callback] = (),
    checkpoint: Path | None = None,
) -> tuple[Network, History]:
    network = loaded.network
    return network, fit(network, train, val, loaded.training, callbacks, checkpoint)


def progress(epochs: int) -> Callback:
    def show(log: EpochLog) -> None:
        line = (
            f"epoch {log.epoch}/{epochs}  lr {log.lr:.2e}"
            f"  loss {log.train_loss:.4f}  acc {log.train_accuracy:.4f}"
        )
        if log.val_loss is not None:
            line += f"  val_loss {log.val_loss:.4f}  val_acc {log.val_accuracy:.4f}"
        print(f"{line}  {log.seconds:.1f}s", flush=True)

    return show
