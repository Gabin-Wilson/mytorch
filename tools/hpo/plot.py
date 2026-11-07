import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from tools.bench.plot import FIGURES_DIR, TRAIN_STYLE, _save, figure, style
from tools.bench.report import _table, number
from tools.data.analyze import INK, INK_SOFT, SERIES
from tools.data.extract import EXIT_ERROR
from tools.hpo.space import Param, Space, SpaceError
from tools.hpo.trial import TrialResult, layers_text, load_journal, load_search

# Size of the network, shown next to the parameters it results from.
PARAM_COUNT = "paramètres"
COLUMNS = 4
# Trials whose mean score measures how good the best region found is, not only the best trial.
TOP = 5
# Log axes are marked at 1, 2 and 5 times each power of ten, so a range under a decade has labels.
LOG_TICKS = (1.0, 2.0, 5.0)


def best_so_far(results: Sequence[TrialResult]) -> list[float]:
    return [float(v) for v in np.maximum.accumulate([result.score for result in results])]


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def importance(results: Sequence[TrialResult], space: Space) -> list[tuple[str, float, str]]:
    # Rank correlation between each parameter and the score, with the value of the best trial.
    best = max(results, key=lambda result: result.score)
    scores = [result.score for result in results]
    rows = []
    for param in _shown(space):
        values = [_position(param, result.params[param.name]) for result in results]
        rows.append((param.name, spearman(values, scores), _text(best.params[param.name])))
    counts = [float(result.param_count) for result in results]
    rows.append((PARAM_COUNT, spearman(counts, scores), number(best.param_count)))
    return rows


def importance_table(results: Sequence[TrialResult], space: Space) -> str:
    header = ["Paramètre", "Corrélation de rang avec l'exactitude", "Meilleur essai"]
    rows = [[name, _comma(f"{rho:+.2f}"), value] for name, rho, value in importance(results, space)]
    best = max(results, key=lambda result: result.score)
    rows.append(["couches", "", layers_text(best.params, space)])
    return _table(header, rows) + "\n"


def compare_table(groups: Mapping[str, Sequence[TrialResult]]) -> str:
    header = ["Méthode", "Essais", "Meilleure exactitude val (%)", "Meilleur essai", "Trouvé à"]
    header += [f"Moyenne des {TOP} meilleurs (%)", "Médiane (%)"]
    rows = []
    for label, results in groups.items():
        best = max(results, key=lambda result: result.score)
        scores = sorted((100 * result.score for result in results), reverse=True)
        rows.append(
            [
                label,
                str(len(results)),
                _comma(f"{100 * best.score:.2f}"),
                best.name,
                f"essai {best.index}",
                _comma(f"{np.mean(scores[:TOP]):.2f}"),
                _comma(f"{np.median(scores):.2f}"),
            ]
        )
    return _table(header, rows) + "\n"


def plot_progress(results: Sequence[TrialResult], title: str, path: Path) -> None:
    fig = figure(8, 3.4)
    axes = fig.subplots()
    style(axes, title)
    _draw_method(axes, results, SERIES[1], SERIES[0], "")
    starts = [
        r.index
        for r, prev in zip(results[1:], results, strict=False)
        if r.generation != prev.generation
    ]
    for start in starts:
        axes.axvline(start - 0.5, color=INK_SOFT, alpha=0.3, linewidth=0.8)
    if starts:
        axes.set_xlabel(
            "essai (traits fins : début de chaque génération)", color=INK_SOFT, fontsize=8
        )
    axes.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT, loc="lower right")
    _save(fig, path)


def plot_compare(groups: Mapping[str, Sequence[TrialResult]], title: str, path: Path) -> None:
    fig = figure(8, 3.4)
    axes = fig.subplots()
    style(axes, title)
    for index, (label, results) in enumerate(groups.items()):
        color = SERIES[index % len(SERIES)]
        _draw_method(axes, results, color, color, f"{label} : ")
    axes.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT, loc="lower right")
    _save(fig, path)


def plot_importance(results: Sequence[TrialResult], space: Space, title: str, path: Path) -> None:
    params = _shown(space)
    count = len(params) + 1
    rows = math.ceil(count / COLUMNS)
    fig = figure(11, 2.5 * rows + 0.4)
    panels = np.atleast_1d(fig.subplots(rows, COLUMNS)).ravel()
    scores = [100 * result.score for result in results]
    best = int(np.argmax(scores))
    rhos = {name: rho for name, rho, _ in importance(results, space)}
    for axes, param in zip(panels, params, strict=False):
        values = [_position(param, result.params[param.name]) for result in results]
        _scatter(
            axes, values, scores, best, f"{param.name} (rho {_comma(f'{rhos[param.name]:+.2f}')})"
        )
        if param.kind == "categorical":
            axes.set_xticks(range(len(param.choices)), [_text(c) for c in param.choices])
        elif param.kind == "log_uniform":
            _log_axis(axes)
        elif param.integral:
            axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes = panels[len(params)]
    counts = [result.param_count for result in results]
    _scatter(
        axes, counts, scores, best, f"{PARAM_COUNT} (rho {_comma(f'{rhos[PARAM_COUNT]:+.2f}')})"
    )
    _log_axis(axes)
    for unused in panels[count:]:
        unused.set_visible(False)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    _save(fig, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tables and figures of hyperparameter searches.")
    parser.add_argument("space", type=Path, help="experiments/hpo_space.toml")
    parser.add_argument("runs", type=Path, nargs="+", help="runs/<search id>, several to compare")
    parser.add_argument("--prefix", required=True, help="figure prefix, such as h01")
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    try:
        space = load_search(args.space).space
        groups = {directory.name: load_journal(directory) for directory in args.runs}
        if len(groups) == 1:
            ((name, results),) = groups.items()
            paths = [args.out / f"{args.prefix}_{kind}.png" for kind in ("progress", "importance")]
            plot_progress(results, f"{name} : exactitude val de chaque essai", paths[0])
            plot_importance(
                results, space, f"{name} : exactitude val selon chaque paramètre", paths[1]
            )
            print(importance_table(results, space), end="")
        else:
            paths = [args.out / f"{args.prefix}_compare.png"]
            plot_compare(groups, "Meilleure exactitude val selon le nombre d'essais", paths[0])
            print(compare_table(groups), end="")
        for path in paths:
            print(path)
    except (SpaceError, ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


def _draw_method(
    axes: Any, results: Sequence[TrialResult], points: str, line: str, prefix: str
) -> None:
    x = [result.index for result in results]
    axes.scatter(
        x, [100 * r.score for r in results], s=14, color=points, alpha=0.55, label=f"{prefix}essai"
    )
    best = [100 * value for value in best_so_far(results)]
    axes.step(x, best, where="post", color=line, label=f"{prefix}meilleur jusqu'ici", **TRAIN_STYLE)
    axes.set_xlabel("essai", color=INK_SOFT, fontsize=8)
    axes.set_ylabel("exactitude val (%)", color=INK_SOFT, fontsize=8)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))


def _scatter(axes: Any, x: Sequence[float], y: Sequence[float], best: int, title: str) -> None:
    style(axes, title)
    axes.scatter(x, y, s=12, color=SERIES[1], alpha=0.7)
    axes.scatter([x[best]], [y[best]], s=40, color=SERIES[0], marker="*", zorder=3)
    axes.set_ylabel("val (%)", color=INK_SOFT, fontsize=7)


def _shown(space: Space) -> list[Param]:
    return [p for p in space.params if p.kind != "categorical" or len(p.choices) > 1]


def _position(param: Param, value: Any) -> float:
    # A categorical choice is placed by its rank in the list of choices.
    return float(param.choices.index(value)) if param.kind == "categorical" else float(value)


def _ranks(values: Sequence[float]) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    order = np.argsort(data, kind="stable")
    ranks = np.empty(len(data))
    ranks[order] = np.arange(len(data), dtype=float)
    # Tied values share the mean of their ranks.
    for value in np.unique(data):
        tied = data == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def _log_axis(axes: Any) -> None:
    axes.set_xscale("log")
    axes.xaxis.set_major_locator(LogLocator(subs=LOG_TICKS))
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: _tick(value)))
    axes.xaxis.set_minor_formatter(NullFormatter())


def _tick(value: float) -> str:
    return number(value) if value >= 1 else _comma(f"{value:g}")


def _text(value: Any) -> str:
    return _comma(f"{value:.3g}") if isinstance(value, float) else str(value)


def _comma(text: str) -> str:
    return text.replace(".", ",")


if __name__ == "__main__":
    sys.exit(main())
