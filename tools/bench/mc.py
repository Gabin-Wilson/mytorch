import argparse
import json
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.chessfile import Entry, read_chessfile
from analyzer.data import prepare_eval_data
from analyzer.errors import AnalyzerError
from analyzer.labels import LABEL_SCHEMES
from analyzer.training import load_network
from my_torch.metrics import classification_report
from my_torch.serialization import LoadedNetwork
from tools.bench.evaluate import FULL_LABELS
from tools.bench.plot import FIGURES_DIR, TRAIN_STYLE, _save, figure, style
from tools.bench.report import MATES, _table, points, spread
from tools.bench.run import MODEL, RUNS_DIR, ExperimentError
from tools.data.analyze import INK, INK_SOFT, SERIES
from tools.data.extract import EXIT_ERROR
from tools.data.split import SPLITS_DIR

MC_FILE = "mc.json"
KEYS = ("id", "runs", "variant", "samples", "bins")
# Label of 0 passes on the figures: the classic prediction, dropout off.
CLASSIC = "classique"


@dataclass(frozen=True)
class McExperiment:
    id: str
    runs: Path
    variant: str
    samples: tuple[int, ...]
    bins: int


def load_mc_experiment(path: str | Path) -> McExperiment:
    try:
        with Path(path).open("rb") as handle:
            head = tomllib.load(handle).get("experiment", {})
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ExperimentError(f"{path}: {error}") from None
    unknown = sorted(set(head) - set(KEYS))
    if unknown:
        raise ExperimentError(f"{path}: unknown entry experiment.{unknown[0]}")
    samples = head.get("samples")
    problems = [
        (not isinstance(head.get("id"), str) or not head.get("id"), "experiment.id"),
        (not isinstance(head.get("runs"), str), "experiment.runs"),
        (not isinstance(head.get("variant"), str), "experiment.variant"),
        (
            not isinstance(samples, list) or not samples or not all(map(_count, samples)),
            "experiment.samples",
        ),
        (not _count(head.get("bins")) or not head.get("bins"), "experiment.bins"),
    ]
    for failed, key in problems:
        if failed:
            raise ExperimentError(f"{path}: invalid or missing {key}")
    return McExperiment(
        head["id"], Path(head["runs"]), head["variant"], tuple(samples), head["bins"]
    )


def score_model(
    loaded: LoadedNetwork, entries: Sequence[Entry], samples: Sequence[int], bins: int
) -> dict[str, Any]:
    unlabeled = [replace(entry, label=None) for entry in entries]
    features, _ = prepare_eval_data(unlabeled, loaded.metadata)
    scheme = LABEL_SCHEMES.get(loaded.metadata["labels"])()
    y_true = _indices([str(entry.label) for entry in entries])
    scores, uncertainty = [], None
    for count in samples:
        start = time.perf_counter()
        if count == 0:
            proba, std = loaded.network.predict_proba(features), None
        else:
            # Same generator as the analyzer, so the labels match a --predict with mc_samples.
            rng = np.random.default_rng(loaded.training.seed)
            proba, std = loaded.network.predict_mc(features, count, rng)
        seconds = time.perf_counter() - start
        chosen = proba.argmax(axis=1)
        labels = [scheme.to_label(int(i), e.board) for i, e in zip(chosen, entries, strict=True)]
        y_pred = _indices(labels)
        report = classification_report(y_true, y_pred, FULL_LABELS).to_dict()
        scores.append(
            {
                "samples": count,
                "accuracy": report["accuracy"],
                "macro_f1": report["macro_f1"],
                "mates_f1": {mate: report["per_class"][mate]["f1"] for mate in MATES},
                "seconds": seconds,
            }
        )
        if std is not None and count == max(samples):
            spread_of_choice = std[np.arange(len(chosen)), chosen]
            uncertainty = uncertainty_bins(spread_of_choice, y_true == y_pred, bins)
            uncertainty["samples"] = count
    return {"scores": scores, "uncertainty": uncertainty}


def uncertainty_bins(values: np.ndarray, correct: np.ndarray, bins: int) -> dict[str, Any]:
    # Boards sorted by uncertainty and cut into groups of equal size, so ties cannot empty a group.
    order = np.argsort(values, kind="stable")
    groups = np.array_split(order, bins)
    wrong = ~correct
    return {
        "low": [float(values[g].min()) for g in groups],
        "high": [float(values[g].max()) for g in groups],
        "count": [len(g) for g in groups],
        "error_rate": [float(wrong[g].mean()) for g in groups],
        "mean_correct": float(values[correct].mean()) if correct.any() else 0.0,
        "mean_wrong": float(values[wrong].mean()) if wrong.any() else 0.0,
    }


def run_mc(
    experiment: McExperiment, splits_dir: Path = SPLITS_DIR, runs_dir: Path = RUNS_DIR
) -> list[dict[str, Any]]:
    sources = sorted(experiment.runs.glob(f"{experiment.variant}_s*/{MODEL}"))
    if not sources:
        raise ExperimentError(f"no {MODEL} for variant {experiment.variant} in {experiment.runs}")
    entries = read_chessfile(splits_dir / "val.txt", require_label=True)
    results = []
    for model in sources:
        seed = json.loads((model.parent / "metrics.json").read_text(encoding="utf-8"))["seed"]
        result = {
            "experiment": experiment.id,
            "source": model.parent.as_posix(),
            "variant": experiment.variant,
            "seed": seed,
            **score_model(load_network(model), entries, experiment.samples, experiment.bins),
        }
        output = runs_dir / experiment.id / f"{experiment.variant}_s{seed}"
        output.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=2) + "\n"
        (output / MC_FILE).write_text(text, encoding="utf-8", newline="\n")
        results.append(result)
    return results


def markdown(results: Sequence[Mapping[str, Any]]) -> str:
    header = ["Passes MC", "Runs", "Exactitude val (%)", "F1 macro val (%)"]
    header += [f"F1 {mate} (%)" for mate in MATES] + ["Secondes de prédiction (val)"]
    rows = []
    for index, count in enumerate(result["samples"] for result in results[0]["scores"]):
        scores = [result["scores"][index] for result in results]
        seconds, _ = spread([score["seconds"] for score in scores])
        row = [str(count) if count else f"0 ({CLASSIC})", str(len(scores))]
        row += [points([s["accuracy"] for s in scores]), points([s["macro_f1"] for s in scores])]
        row += [points([s["mates_f1"][mate] for s in scores]) for mate in MATES]
        rows.append([*row, f"{seconds:.1f}".replace(".", ",")])
    tables = [_table(header, rows)]
    if all(result["uncertainty"] for result in results):
        bins = [result["uncertainty"] for result in results]
        header = ["Groupe d'incertitude", "Plateaux", "Écart type du choix", "Taux d'erreur (%)"]
        rows = []
        for index in range(len(bins[0]["count"])):
            low, _ = spread([b["low"][index] for b in bins])
            high, _ = spread([b["high"][index] for b in bins])
            rows.append(
                [
                    str(index + 1),
                    str(bins[0]["count"][index]),
                    f"{low:.3f} à {high:.3f}".replace(".", ","),
                    points([b["error_rate"][index] for b in bins]),
                ]
            )
        tables.append(_table(header, rows))
    return "\n\n".join(tables) + "\n"


def plot_mc(results: Sequence[Mapping[str, Any]], prefix: str, figures: Path) -> list[Path]:
    counts = [score["samples"] for score in results[0]["scores"]]
    ticks = [str(count) if count else CLASSIC for count in counts]
    fig = figure(9, 3.4)
    score_axes, cost_axes = fig.subplots(1, 2)
    panels = ((score_axes, "accuracy", "Exactitude val (%)"), (cost_axes, "seconds", "Secondes"))
    for axes, key, title in panels:
        style(axes, f"{title} selon le nombre de passes")
        scale = 100 if key == "accuracy" else 1
        stats = [spread([scale * r["scores"][i][key] for r in results]) for i in range(len(counts))]
        means, stds = zip(*stats, strict=True)
        color = SERIES[0] if key == "accuracy" else SERIES[2]
        axes.errorbar(
            range(len(counts)), means, yerr=stds, color=color, marker="o", capsize=3, **TRAIN_STYLE
        )
        axes.set_xticks(range(len(counts)), ticks)
    fig.suptitle(f"{prefix} : MC dropout en validation", color=INK, fontsize=11, x=0.01, ha="left")
    paths = [figures / f"{prefix}_mc.png"]
    _save(fig, paths[0])
    if all(result["uncertainty"] for result in results):
        paths.append(figures / f"{prefix}_uncertainty.png")
        _plot_uncertainty([result["uncertainty"] for result in results], prefix, paths[1])
    return paths


def _plot_uncertainty(bins: Sequence[Mapping[str, Any]], prefix: str, path: Path) -> None:
    fig = figure(7, 3.4)
    axes = fig.subplots()
    title = f"{prefix} : taux d'erreur par groupe d'incertitude ({bins[0]['samples']} passes)"
    style(axes, title)
    stats = [spread([100 * b["error_rate"][i] for b in bins]) for i in range(len(bins[0]["count"]))]
    means, stds = zip(*stats, strict=True)
    positions = np.arange(1, len(means) + 1)
    axes.bar(positions, means, 0.7, yerr=stds, capsize=3, color=SERIES[1])
    axes.set_xticks(positions)
    axes.set_xlabel(
        "groupes de taille égale, du moins incertain au plus incertain", color=INK_SOFT, fontsize=8
    )
    axes.set_ylabel("erreurs (%), moyenne ± écart type", color=INK_SOFT, fontsize=8)
    _save(fig, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classic prediction against MC dropout passes.")
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    try:
        experiment = load_mc_experiment(args.experiment)
        results = run_mc(experiment)
        print(markdown(results), end="")
        for path in plot_mc(results, experiment.id.split("_")[0], args.out):
            print(path)
    except (ExperimentError, AnalyzerError, ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


def _indices(labels: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(FULL_LABELS)}
    return np.array([index[label] for label in labels], dtype=np.int64)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


if __name__ == "__main__":
    sys.exit(main())
