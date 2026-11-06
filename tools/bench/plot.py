import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullFormatter

from tools.bench.evaluate import FULL_LABELS
from tools.bench.report import Run, by_variant, load_runs, spread
from tools.data.analyze import AXIS, DPI, GRID, INK, INK_SOFT, SERIES, SURFACE
from tools.data.extract import EXIT_ERROR

FIGURES_DIR = Path("docs/figures")
# Seeds of one variant share its color; validation curves are dashed.
TRAIN_STYLE = {"linestyle": "-", "linewidth": 1.4}
VAL_STYLE = {"linestyle": "--", "linewidth": 1.4}
SEED_ALPHA = 0.85
CURVES = (("loss", "Perte"), ("accuracy", "Exactitude"))
# Metrics a variant can be placed by on the x axis of the scaling figure.
SCALING = {"params": "paramètres", "train_size": "plateaux d'entraînement"}
# Curves of up to 8 variants keep distinct colors.
VARIANT_COLORS = (*SERIES, "#7b61c9", "#0f9fb5", "#8a8f98")


def style(axes: Any, title: str) -> None:
    axes.set_facecolor(SURFACE)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(AXIS)
    axes.tick_params(colors=AXIS, labelcolor=INK_SOFT, labelsize=8)
    axes.set_axisbelow(True)
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_title(title, loc="left", color=INK, fontsize=10)


def figure(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), dpi=DPI, facecolor=SURFACE, layout="constrained")


def plot_curves(runs: Sequence[Run], title: str, path: Path) -> None:
    fig = figure(9, 3.6)
    panels = fig.subplots(1, len(CURVES))
    groups = by_variant(runs)
    for axes, (key, name) in zip(panels, CURVES, strict=True):
        style(axes, f"{name} par époque (trait plein : train, tirets : val)")
        for color_index, (variant, members) in enumerate(groups.items()):
            color = VARIANT_COLORS[color_index % len(VARIANT_COLORS)]
            for order, run in enumerate(members):
                epochs = [log["epoch"] for log in run.history["epochs"]]
                label = variant if order == 0 else None
                train = [log[f"train_{key}"] for log in run.history["epochs"]]
                val = [log[f"val_{key}"] for log in run.history["epochs"]]
                axes.plot(epochs, train, color=color, alpha=SEED_ALPHA, label=label, **TRAIN_STYLE)
                axes.plot(epochs, val, color=color, alpha=SEED_ALPHA, **VAL_STYLE)
        axes.set_xlabel("époque", color=INK_SOFT, fontsize=8)
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    panels[0].legend(frameon=False, fontsize=8, labelcolor=INK_SOFT)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    _save(fig, path)


def plot_confusion(run: Run, title: str, path: Path) -> None:
    counts = np.array(run.metrics["val"]["confusion"], dtype=float)
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    fig = figure(6, 5)
    axes = fig.subplots()
    style(axes, title)
    axes.grid(False)
    axes.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(FULL_LABELS))
    axes.set_xticks(ticks, FULL_LABELS, rotation=30, ha="right")
    axes.set_yticks(ticks, FULL_LABELS)
    axes.set_xlabel("prédit", color=INK_SOFT, fontsize=8)
    axes.set_ylabel("attendu", color=INK_SOFT, fontsize=8)
    for row in ticks:
        for column in ticks:
            ink = SURFACE if shares[row, column] > 0.5 else INK
            text = f"{100 * shares[row, column]:.1f} %\n{int(counts[row, column])}"
            axes.text(
                column, row, text.replace(".", ","), ha="center", va="center", color=ink, fontsize=7
            )
    _save(fig, path)


def plot_bars(runs: Sequence[Run], title: str, path: Path) -> None:
    groups = by_variant(runs)
    metrics = (("accuracy", "exactitude"), ("macro_f1", "F1 macro"))
    fig = figure(max(4, 1.6 * len(groups) + 2), 3.4)
    axes = fig.subplots()
    style(axes, title)
    axes.grid(axis="x", visible=False)
    width = 0.8 / len(metrics)
    positions = np.arange(len(groups))
    for index, (key, name) in enumerate(metrics):
        stats = [
            spread([100 * run.metrics["val"][key] for run in members])
            for members in groups.values()
        ]
        means, stds = zip(*stats, strict=True)
        offsets = positions + (index - (len(metrics) - 1) / 2) * width
        axes.bar(offsets, means, width * 0.9, yerr=stds, capsize=3, color=SERIES[index], label=name)
        for x, mean, std in zip(offsets, means, stds, strict=True):
            axes.text(
                x,
                mean + std,
                f"{mean:.2f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK_SOFT,
            )
    axes.set_xticks(positions, list(groups))
    low = min(100 * run.metrics["val"]["macro_f1"] for run in runs)
    axes.set_ylim(max(0, low - 5), 100)
    axes.set_ylabel("validation (%), moyenne ± écart type", color=INK_SOFT, fontsize=8)
    axes.legend(
        frameon=False,
        fontsize=8,
        labelcolor=INK_SOFT,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=len(metrics),
    )
    _save(fig, path)


def plot_scaling(runs: Sequence[Run], key: str, title: str, path: Path) -> None:
    # One point per variant, placed by the mean of the metric, sorted along the x axis.
    groups = sorted(
        by_variant(runs).items(), key=lambda item: spread([r.metrics[key] for r in item[1]])[0]
    )
    x = [spread([run.metrics[key] for run in members])[0] for _, members in groups]
    fig = figure(9, 3.6)
    score, cost = fig.subplots(1, 2)
    style(score, "Exactitude à la meilleure époque (%), moyenne ± écart type")
    for index, (split, name) in enumerate((("val", "validation"), ("train", "entraînement"))):
        stats = [
            spread([100 * run.best[f"{split}_accuracy"] for run in members])
            for _, members in groups
        ]
        means, stds = zip(*stats, strict=True)
        line = TRAIN_STYLE if split == "train" else VAL_STYLE
        score.errorbar(
            x, means, yerr=stds, color=SERIES[index], capsize=3, marker="o", label=name, **line
        )
    for value, (variant, members) in zip(x, groups, strict=True):
        top = spread([100 * run.best["val_accuracy"] for run in members])[0]
        score.annotate(
            variant,
            (value, top),
            textcoords="offset points",
            xytext=(0, -12),
            ha="center",
            fontsize=7,
            color=INK_SOFT,
        )
    score.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT)
    style(cost, "Secondes par époque")
    seconds = [spread([run.metrics["seconds_per_epoch"] for run in m])[0] for _, m in groups]
    cost.plot(x, seconds, color=SERIES[2], marker="o", **TRAIN_STYLE)
    for axes in (score, cost):
        axes.set_xscale("log")
        axes.xaxis.set_minor_formatter(NullFormatter())
        axes.set_xlabel(f"{SCALING[key]} (échelle log)", color=INK_SOFT, fontsize=8)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    _save(fig, path)


def plot_experiment(directory: Path, figures: Path, scaling: str | None = None) -> list[Path]:
    runs = load_runs(directory)
    prefix = directory.name.split("_")[0]
    best = max(runs, key=lambda run: run.metrics["val"]["accuracy"])
    paths = [figures / f"{prefix}_{kind}.png" for kind in ("curves", "confusion", "bars")]
    plot_curves(runs, f"{directory.name} : courbes d'apprentissage ({len(runs)} runs)", paths[0])
    plot_confusion(
        best, f"Matrice de confusion en validation, {best.variant} s{best.seed}", paths[1]
    )
    plot_bars(runs, f"{directory.name} : scores de validation par variante", paths[2])
    if scaling:
        paths.append(figures / f"{prefix}_scaling.png")
        title = f"{directory.name} : score et coût selon les {SCALING[scaling]}"
        plot_scaling(runs, scaling, title, paths[-1])
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Figures of the runs of an experiment.")
    parser.add_argument("runs", type=Path, help="runs/<experiment id>")
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--scaling", choices=tuple(SCALING), help="also plot score and cost against this metric"
    )
    args = parser.parse_args(argv)
    try:
        for path in plot_experiment(args.runs, args.out, args.scaling):
            print(path)
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


if __name__ == "__main__":
    sys.exit(main())
