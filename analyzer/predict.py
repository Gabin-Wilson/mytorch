from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from analyzer.chessfile import Entry
from analyzer.constants import DEFAULT_MC_SAMPLES
from analyzer.data import prepare_eval_data
from analyzer.errors import AnalyzerError
from analyzer.labels import LABEL_SCHEMES
from my_torch.serialization import LoadedNetwork


def predict_labels(loaded: LoadedNetwork, entries: Sequence[Entry]) -> list[str]:
    if not entries:
        return []
    unlabeled = [replace(entry, label=None) for entry in entries]
    features, _ = prepare_eval_data(unlabeled, loaded.metadata)
    samples = mc_samples(loaded.metadata)
    if samples > 0:
        rng = np.random.default_rng(loaded.training.seed)
        mean, _ = loaded.network.predict_mc(features, samples, rng)
        indices = mean.argmax(axis=1)
    else:
        indices = loaded.network.predict(features)
    scheme = LABEL_SCHEMES.get(loaded.metadata["labels"])()
    return [scheme.to_label(int(i), e.board) for i, e in zip(indices, entries, strict=True)]


def mc_samples(metadata: Mapping[str, Any]) -> int:
    samples = metadata.get("mc_samples", DEFAULT_MC_SAMPLES)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
        raise AnalyzerError(f"metadata.mc_samples must be a positive integer or 0, got {samples!r}")
    return samples
