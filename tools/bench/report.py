import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tools.data.extract import EXIT_ERROR

BUCKETS = ("10_pieces", "20_pieces", "many_pieces")
MATES = ("Checkmate White", "Checkmate Black")


@dataclass(frozen=True)
class Run:
    variant: str
    seed: int
    metrics: Mapping[str, Any]
    history: Mapping[str, Any]

    @property
    def best(self) -> Mapping[str, Any]:
        return self.history["epochs"][self.history["best_epoch"] - 1]


def load_runs(directory: Path) -> list[Run]:
    runs = []
    for path in sorted(directory.glob("*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        history = json.loads((path.parent / "history.json").read_text(encoding="utf-8"))
        runs.append(Run(metrics["variant"], metrics["seed"], metrics, history))
    if not runs:
        raise ValueError(f"no run found in {directory}")
    return runs


def by_variant(runs: Sequence[Run]) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = {}
    for run in runs:
        groups.setdefault(run.variant, []).append(run)
    return groups


def spread(values: Sequence[float]) -> tuple[float, float]:
    data = np.asarray(values, dtype=float)
    return float(data.mean()), float(data.std(ddof=1)) if len(data) > 1 else 0.0


def points(values: Sequence[float]) -> str:
    mean, std = spread([100 * value for value in values])
    return f"{mean:.2f} ± {std:.2f}".replace(".", ",")


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def markdown(runs: Sequence[Run]) -> str:
    groups = by_variant(runs)
    sections = [_main_table(groups), _bucket_table(groups, "val")]
    if all("test" in run.metrics for run in runs):
        sections.append(_test_table(groups))
    return "\n\n".join(sections) + "\n"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _column(runs: Sequence[Run], pick: Callable[[Run], float]) -> str:
    return points([pick(run) for run in runs])


def _main_table(groups: Mapping[str, Sequence[Run]]) -> str:
    header = ["Variante", "Runs", "Exactitude val (%)", "F1 macro val (%)"]
    header += [f"F1 {mate} (%)" for mate in MATES]
    header += ["Écart train - val (points)", "Époques", "s / époque", "Paramètres"]
    rows = []
    for variant, runs in groups.items():
        row = [variant, str(len(runs))]
        row.append(_column(runs, lambda r: r.metrics["val"]["accuracy"]))
        row.append(_column(runs, lambda r: r.metrics["val"]["macro_f1"]))
        for mate in MATES:
            row.append(_column(runs, lambda r, m=mate: r.metrics["val"]["per_class"][m]["f1"]))
        row.append(_column(runs, lambda r: r.best["train_accuracy"] - r.best["val_accuracy"]))
        epochs, _ = spread([run.metrics["epochs"] for run in runs])
        seconds, _ = spread([run.metrics["seconds_per_epoch"] for run in runs])
        row += [f"{epochs:.1f}".replace(".", ","), f"{seconds:.1f}".replace(".", ",")]
        row.append(number(runs[0].metrics["params"]))
        rows.append(row)
    return _table(header, rows)


def _bucket_table(groups: Mapping[str, Sequence[Run]], split: str) -> str:
    header = ["Variante", *[f"Exactitude {split} {bucket} (%)" for bucket in BUCKETS]]
    rows = [
        [variant]
        + [
            _column(runs, lambda r, b=bucket: r.metrics[split]["buckets"][b]["accuracy"])
            for bucket in BUCKETS
        ]
        for variant, runs in groups.items()
    ]
    return _table(header, rows)


def _test_table(groups: Mapping[str, Sequence[Run]]) -> str:
    header = ["Variante", "Exactitude test (%)", "F1 macro test (%)"]
    header += [f"Exactitude test {bucket} (%)" for bucket in BUCKETS]
    rows = []
    for variant, runs in groups.items():
        row = [variant, _column(runs, lambda r: r.metrics["test"]["accuracy"])]
        row.append(_column(runs, lambda r: r.metrics["test"]["macro_f1"]))
        for bucket in BUCKETS:
            row.append(
                _column(runs, lambda r, b=bucket: r.metrics["test"]["buckets"][b]["accuracy"])
            )
        rows.append(row)
    return _table(header, rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Markdown tables of the runs of an experiment.")
    parser.add_argument("runs", type=Path, help="runs/<experiment id>")
    args = parser.parse_args(argv)
    try:
        print(markdown(load_runs(args.runs)), end="")
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


if __name__ == "__main__":
    sys.exit(main())
