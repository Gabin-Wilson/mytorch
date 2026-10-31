from typing import Any

import numpy as np
import pytest

from analyzer.chessfile import Entry
from analyzer.data import encode_entries, prepare_eval_data, prepare_training_data
from analyzer.encoding import ENCODERS
from analyzer.errors import AnalyzerError
from analyzer.fen import parse_fen
from analyzer.labels import LABEL_SCHEMES, LabelError

ENTRIES = [
    Entry(parse_fen("8/8/8/8/8/8/8/k1K5 w"), "Nothing", 1),
    Entry(parse_fen("8/8/8/8/8/8/8/k1K5 b"), "Check White", 2),
    Entry(parse_fen("8/8/8/8/8/8/8/k1K5 w"), None, 4),
    Entry(parse_fen("8/8/8/8/8/8/8/k1K5 w"), "Checkmate Black", 5),
]
METADATA = {"encoder": "onehot769", "labels": "full5", "augment": [], "resample": "none"}


def test_encode_entries_types_and_missing_labels() -> None:
    features, labels = encode_entries(
        ENTRIES, ENCODERS.get("onehot769")(), LABEL_SCHEMES.get("full5")()
    )
    assert features.dtype == np.float32
    assert features.shape == (4, 769)
    assert labels.dtype == np.int64
    assert labels.tolist() == [0, 1, -1, 4]


def test_label_errors_report_the_line() -> None:
    bad = [*ENTRIES, Entry(parse_fen("8/8/8/8/8/8/8/k1K5 w"), "Check White", 9)]
    with pytest.raises(LabelError, match="line 9: label 'Check White' names the side to move"):
        encode_entries(bad, ENCODERS.get("canonical768")(), LABEL_SCHEMES.get("canonical3")())


def test_prepare_training_data_matches_encode_entries() -> None:
    features, labels = prepare_training_data(ENTRIES, METADATA, seed=1)
    expected = encode_entries(ENTRIES, ENCODERS.get("onehot769")(), LABEL_SCHEMES.get("full5")())
    np.testing.assert_array_equal(features, expected[0])
    np.testing.assert_array_equal(labels, expected[1])


def test_prepare_eval_data_with_the_canonical_pair() -> None:
    metadata = {"encoder": "canonical768", "labels": "canonical3"}
    features, labels = prepare_eval_data(ENTRIES, metadata)
    assert features.shape == (4, 768)
    assert labels.tolist() == [0, 1, -1, 2]


def test_defaults_and_inputs_untouched() -> None:
    entries = list(ENTRIES)
    prepare_training_data(entries, {"encoder": "onehot769", "labels": "full5"}, seed=1)
    assert entries == ENTRIES


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"encoder": None}, "metadata.encoder is missing"),
        ({"labels": None}, "metadata.labels is missing"),
        ({"encoder": "planes"}, "metadata.encoder: unknown encoder 'planes'"),
        ({"labels": "full6"}, "metadata.labels: unknown label scheme 'full6'"),
        ({"encoder": ["onehot769"]}, "metadata.encoder"),
        ({"augment": ["mirror"]}, r"unknown augmentation\(s\) \['mirror'\]"),
        ({"augment": "mirror"}, "metadata.augment must be a list"),
        ({"resample": "oversample"}, "metadata.resample: unknown method 'oversample'"),
    ],
)
def test_unknown_or_missing_metadata_is_rejected(change: dict[str, Any], message: str) -> None:
    metadata = {key: value for key, value in {**METADATA, **change}.items() if value is not None}
    with pytest.raises(AnalyzerError, match=message):
        prepare_training_data(ENTRIES, metadata, seed=1)
    with pytest.raises(AnalyzerError, match=message):
        prepare_eval_data(ENTRIES, metadata)
