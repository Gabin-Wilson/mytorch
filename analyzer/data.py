from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from analyzer.augment import TRANSFORMS, augment
from analyzer.chessfile import Entry
from analyzer.constants import DEFAULT_AUGMENT, DEFAULT_RESAMPLE, NO_LABEL
from analyzer.encoding import ENCODERS, Encoder
from analyzer.errors import AnalyzerError
from analyzer.labels import LABEL_SCHEMES, LabelError, LabelScheme
from my_torch.registry import Registry, UnknownComponentError

AUGMENTATIONS = tuple(TRANSFORMS)
OVERSAMPLE = "oversample"
RESAMPLINGS = (DEFAULT_RESAMPLE, OVERSAMPLE)


def encode_entries(
    entries: Sequence[Entry], encoder: Encoder, scheme: LabelScheme
) -> tuple[np.ndarray, np.ndarray]:
    labels = _class_indices(entries, scheme)
    return encoder.encode([entry.board for entry in entries]), labels


def prepare_training_data(
    entries: Sequence[Entry], metadata: Mapping[str, Any], seed: int
) -> tuple[np.ndarray, np.ndarray]:
    encoder, scheme = _components(metadata)
    augmented = _augment(entries, metadata, seed)
    resampled = _resample(augmented, metadata, scheme, seed)
    return encode_entries(resampled, encoder, scheme)


def prepare_eval_data(
    entries: Sequence[Entry], metadata: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    encoder, scheme = _components(metadata)
    _augmentations(metadata)
    _resampling(metadata)
    return encode_entries(entries, encoder, scheme)


def _class_indices(entries: Sequence[Entry], scheme: LabelScheme) -> np.ndarray:
    labels = np.empty(len(entries), dtype=np.int64)
    for row, entry in enumerate(entries):
        try:
            labels[row] = (
                NO_LABEL if entry.label is None else scheme.to_index(entry.label, entry.board)
            )
        except LabelError as error:
            raise LabelError(f"line {entry.line_no}: {error}") from None
    return labels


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
    kinds = _augmentations(metadata)
    return augment(entries, kinds) if kinds else entries


def _resample(
    entries: Sequence[Entry], metadata: Mapping[str, Any], scheme: LabelScheme, seed: int
) -> Sequence[Entry]:
    if _resampling(metadata) == DEFAULT_RESAMPLE:
        return entries
    # Each class of the scheme gets random copies of its own entries until it is as large as the
    # largest class. The original entries come first, in their order.
    labels = _class_indices(entries, scheme)
    classes, counts = np.unique(labels, return_counts=True)
    rng = np.random.default_rng(seed)
    extra = [
        rng.choice(np.flatnonzero(labels == label), counts.max() - count)
        for label, count in zip(classes, counts, strict=True)
    ]
    rows = np.concatenate([np.arange(len(entries)), *extra])
    return [entries[row] for row in rows]
