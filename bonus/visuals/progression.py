"""Accuracy of the delivered network, step by step, read from runs/."""

import json
import sys
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D

from bonus.visuals.settings import SettingsError, require, run
from tools.bench.plot import figure, style
from tools.bench.report import by_variant, load_runs, spread
from tools.data.analyze import INK, INK_SOFT, MUTED, SERIES, SURFACE

FIGURE_NAME = "progression.png"
DATA_NAME = "progression.json"
STEP_FIELDS = ("id", "runs", "variant", "decision", "fr", "en")
TRIED_FIELDS = ("id", "fr", "en")
LABEL_WIDTH = 24
Y_MARGIN = 1.6
# Horizontal shift of a test point, so that it does not hide the validation point of its step.
TEST_SHIFT = 0.16
SUBTITLE = "Exactitude en validation sur les 5 libellés, à chaque décision retenue"
VAL_COLOR, TEST_COLOR = SERIES[0], SERIES[1]


@dataclass(frozen=True)
class Score:
    seeds: list[float]
    mean: float
    std: float


@dataclass(frozen=True)
class Step:
    id: str
    decision: str
    fr: str
    en: str
    val: Score
    test: Score | None


def score(values: Sequence[float]) -> Score:
    percents = [100 * value for value in values]
    mean, std = spread(percents)
    return Score(percents, mean, std)


def load_step(table: Mapping[str, Any], runs_dir: Path) -> Step:
    fields = {key: require(table, key, str, "progression.steps") for key in STEP_FIELDS}
    groups = by_variant(load_runs(runs_dir / fields["runs"]))
    members = groups.get(fields["variant"])
    if not members:
        raise SettingsError(f"{fields['id']}: no run of variant '{fields['variant']}'")
    tested = all("test" in member.metrics for member in members)
    return Step(
        id=fields["id"],
        decision=fields["decision"],
        fr=fields["fr"],
        en=fields["en"],
        val=score([member.metrics["val"]["accuracy"] for member in members]),
        test=score([member.metrics["test"]["accuracy"] for member in members]) if tested else None,
    )


def load_tried(settings: Mapping[str, Any]) -> list[dict[str, str]]:
    tried = settings["progression"].get("tried", [])
    return [{key: require(t, key, str, "progression.tried") for key in TRIED_FIELDS} for t in tried]


def french(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def plot(steps: Sequence[Step], tried: Sequence[Mapping[str, str]], path: Path) -> None:
    fig = figure(10.5, 5.2)
    axes = fig.subplots()
    style(axes, "")
    axes.set_title(SUBTITLE, loc="left", color=INK_SOFT, fontsize=10)
    axes.grid(axis="x", visible=False)
    xs = list(range(len(steps)))
    means = [step.val.mean for step in steps]
    axes.step([*xs, xs[-1] + 0.5], [*means, means[-1]], where="post", color=VAL_COLOR, lw=2)
    for x, step in enumerate(steps):
        axes.scatter([x] * len(step.val.seeds), step.val.seeds, s=14, color=VAL_COLOR, alpha=0.3)
        axes.scatter(x, step.val.mean, s=64, color=VAL_COLOR, edgecolor=SURFACE, lw=2, zorder=4)
        axes.annotate(
            f"{french(step.val.mean)} %",
            (x, step.val.mean),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=9,
            weight="semibold",
        )
        if x > 0:
            gain = step.val.mean - steps[x - 1].val.mean
            # Under the previous plateau, next to the riser: short risers leave no room beside them.
            axes.annotate(
                f"{'+' if gain >= 0 else ''}{french(gain)}",
                (x, steps[x - 1].val.mean),
                xytext=(-5, -5),
                textcoords="offset points",
                ha="right",
                va="top",
                color=INK_SOFT,
                fontsize=8,
            )
        if step.test is not None:
            _plot_test(axes, x + TEST_SHIFT, step.test)
    _finish_axes(axes, steps)
    _legend(axes, steps)
    title = f"De {french(means[0])} % à {french(means[-1])} %, une décision mesurée à la fois"
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    if tried:
        names = ", ".join(f"{t['fr']} ({t['id']})" for t in tried)
        fig.supxlabel(f"Essayés sans gain : {names}.", x=0.01, ha="left", color=MUTED, fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def _plot_test(axes: Any, x: float, test: Score) -> None:
    axes.scatter(
        x, test.mean, s=46, marker="D", color=TEST_COLOR, edgecolor=SURFACE, lw=2, zorder=5
    )
    axes.annotate(
        french(test.mean),
        (x, test.mean),
        xytext=(0, -9),
        textcoords="offset points",
        ha="center",
        va="top",
        color=INK_SOFT,
        fontsize=8,
    )


def _finish_axes(axes: Any, steps: Sequence[Step]) -> None:
    labels = [f"{s.id} · {s.decision}\n{textwrap.fill(s.fr, LABEL_WIDTH)}" for s in steps]
    axes.set_xticks(range(len(steps)), labels, fontsize=8, color=INK_SOFT)
    axes.tick_params(axis="x", length=0, pad=8)
    values = [v for s in steps for v in (*s.val.seeds, *(s.test.seeds if s.test else ()))]
    axes.set_ylim(min(values) - Y_MARGIN, max(values) + Y_MARGIN)
    axes.set_xlim(-0.5, len(steps) - 0.5)
    axes.set_ylabel("exactitude (%)", color=INK_SOFT, fontsize=8)


def _legend(axes: Any, steps: Sequence[Step]) -> None:
    seeds = {len(step.val.seeds) for step in steps}
    count = f"{seeds.pop()} graines" if len(seeds) == 1 else "graines"
    handles = [
        Line2D([], [], color=VAL_COLOR, lw=2, marker="o", ms=7, mew=0),
        Line2D([], [], color=VAL_COLOR, lw=0, marker="o", ms=4, alpha=0.3),
        Line2D([], [], color=TEST_COLOR, lw=0, marker="D", ms=6, mew=0),
    ]
    labels = [f"validation, moyenne de {count}", "une graine", "test, mesuré une seule fois"]
    if not any(step.test for step in steps):
        handles, labels = handles[:2], labels[:2]
    axes.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK_SOFT, loc="lower right")


def build(settings: dict[str, Any]) -> None:
    paths = settings["paths"]
    runs_dir = Path(require(paths, "runs", str, "paths"))
    tables = settings["progression"].get("steps", [])
    if not tables:
        raise SettingsError("progression.steps is empty")
    steps = [load_step(table, runs_dir) for table in tables]
    tried = load_tried(settings)
    plot(steps, tried, Path(require(paths, "figures", str, "paths")) / FIGURE_NAME)
    data_dir = Path(require(paths, "web_data", str, "paths"))
    data_dir.mkdir(parents=True, exist_ok=True)
    payload = {"steps": [asdict(step) for step in steps], "tried": tried}
    (data_dir / DATA_NAME).write_text(json.dumps(payload, indent=1), encoding="utf-8")


def main() -> int:
    return run(build)


if __name__ == "__main__":
    sys.exit(main())
