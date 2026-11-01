import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.chessfile import Entry, read_chessfile
from analyzer.labels import LABEL_SCHEMES
from analyzer.predict import predict_labels
from analyzer.training import load_network
from my_torch.metrics import Report, classification_report
from my_torch.serialization import LoadedNetwork
from tools.data.split import piece_bucket

# Every network is scored on the complete labels, whatever its output scheme.
FULL_LABELS = LABEL_SCHEMES.get("full5").classes


@dataclass(frozen=True)
class EvalResult:
    report: Report
    buckets: Mapping[str, Report]
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.report.to_dict(),
            "buckets": {name: report.to_dict() for name, report in self.buckets.items()},
            "seconds": self.seconds,
        }


def evaluate(nn_path: str | Path, labeled_file: str | Path) -> EvalResult:
    entries = read_chessfile(labeled_file, require_label=True)
    return evaluate_loaded(load_network(Path(nn_path)), entries)


def evaluate_loaded(loaded: LoadedNetwork, entries: Sequence[Entry]) -> EvalResult:
    start = time.perf_counter()
    predicted = predict_labels(loaded, entries)
    seconds = time.perf_counter() - start
    y_true = _indices([str(entry.label) for entry in entries])
    y_pred = _indices(predicted)
    rows: dict[str, list[int]] = defaultdict(list)
    for row, entry in enumerate(entries):
        rows[piece_bucket(entry.board)].append(row)
    buckets = {
        name: classification_report(y_true[members], y_pred[members], FULL_LABELS)
        for name, members in sorted(rows.items())
    }
    return EvalResult(classification_report(y_true, y_pred, FULL_LABELS), buckets, seconds)


def _indices(labels: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(FULL_LABELS)}
    unknown = sorted(set(labels) - set(index))
    if unknown:
        raise ValueError(f"labels outside of {FULL_LABELS}: {unknown}")
    return np.array([index[label] for label in labels], dtype=np.int64)
