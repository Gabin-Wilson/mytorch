from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from analyzer.chessfile import Entry
from analyzer.constants import DEFAULT_AUGMENT, DEFAULT_RESAMPLE, NO_LABEL
from analyzer.encoding import ENCODERS, Encoder
from analyzer.errors import AnalyzerError
from analyzer.labels import LABEL_SCHEMES, LabelError, LabelScheme
from my_torch.registry import Registry, UnknownComponentError

AUGMENTATIONS: tuple[str, ...] = ()
RESAMPLINGS = (DEFAULT_RESAMPLE,)


def encode_entries(
    entries: Sequence[Entry], encoder: Encoder, scheme: LabelScheme
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.empty(len(entries), dtype=np.int64)
    for row, entry in enumerate(entries):
        try:
            labels[row] = (
                NO_LABEL if entry.label is None else scheme.to_index(entry.label, entry.board)
            )
        except LabelError as error:
            raise LabelError(f"line {entry.line_no}: {error}") from None
    return encoder.encode([entry.board for entry in entries]), labels


def prepare_training_data(
    entries: Sequence[Entry], metadata: Mapping[str, Any], seed: int
) -> tuple[np.ndarray, np.ndarray]:
    encoder, scheme = _components(metadata)
    augmented = _augment(entries, metadata, seed)
    resampled = _resample(augmented, metadata, seed)
    return encode_entries(resampled, encoder, scheme)


def prepare_eval_data(
    entries: Sequence[Entry], metadata: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    encoder, scheme = _components(metadata)
    _augmentations(metadata)
    _resampling(metadata)
    return encode_entries(entries, encoder, scheme)


def _components(metadata: Mapping[str, Any]) -> tuple[Encoder, LabelScheme]:
    return _component(ENCODERS, metadata, "encoder")(), _component(
        LABEL_SCHEMES, metadata, "labels"
    )()


def _component[T](registry: Registry[T], metadata: Mapping[str, Any], key: str) -> type[T]:
    if key not in metadata:
        raise AnalyzerError(f"metadata.{key} is missing")
    try:
        return registry.get(metadata[key])
    except (UnknownComponentError, TypeError) as error:
        raise AnalyzerError(f"metadata.{key}: {error}") from None


def _augmentations(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    kinds = metadata.get("augment", DEFAULT_AUGMENT)
    if isinstance(kinds, str) or not isinstance(kinds, Sequence):
        raise AnalyzerError(f"metadata.augment must be a list, got {kinds!r}")
    unknown = [kind for kind in kinds if kind not in AUGMENTATIONS]
    if unknown:
        raise AnalyzerError(f"metadata.augment: unknown augmentation(s) {unknown}")
    return tuple(kinds)


def _resampling(metadata: Mapping[str, Any]) -> str:
    method = metadata.get("resample", DEFAULT_RESAMPLE)
    if method not in RESAMPLINGS:
        raise AnalyzerError(
            f"metadata.resample: unknown method {method!r} (expected {RESAMPLINGS})"
        )
    return method


def _augment(entries: Sequence[Entry], metadata: Mapping[str, Any], seed: int) -> Sequence[Entry]:
    _augmentations(metadata)
    return entries


def _resample(entries: Sequence[Entry], metadata: Mapping[str, Any], seed: int) -> Sequence[Entry]:
    _resampling(metadata)
    return entries
