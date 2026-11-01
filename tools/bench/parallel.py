import argparse
import json
import multiprocessing
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from analyzer.errors import AnalyzerError
from my_torch.config import ConfigError
from tools.bench.run import (
    ExperimentError,
    Job,
    RunResult,
    load_experiment,
    run_experiment,
    run_job,
)
from tools.data.analyze import AXIS, DPI, GRID, INK, INK_SOFT, SERIES, SURFACE
from tools.data.extract import EXIT_ERROR

# Every BLAS backend numpy may use reads one of these when it starts.
BLAS_THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
WORKER_THREADS = "1"
TIMING = "timing.json"
FIGURES_DIR = Path("docs/figures")


def run_many(jobs: Sequence[Job], workers: int) -> list[RunResult]:
    if workers == 1:
        return [run_job(job) for job in jobs]
    return pool_map(run_job, jobs, workers)


def pool_map[T, R](function: Callable[[T], R], items: Sequence[T], workers: int) -> list[R]:
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    # Fresh interpreters (spawn) read the thread limits before importing numpy.
    with single_thread_blas():
        context = multiprocessing.get_context("spawn")
        with context.Pool(workers, maxtasksperchild=1) as pool:
            return pool.map(function, items, chunksize=1)


@contextmanager
def single_thread_blas() -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in BLAS_THREADS}
    os.environ.update(dict.fromkeys(BLAS_THREADS, WORKER_THREADS))
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def benchmark(path: Path, workers: Sequence[int], runs_dir: Path) -> dict[str, Any]:
    experiment = load_experiment(path)
    seconds, outcomes = [], []
    for count in workers:
        start = time.perf_counter()
        results = run_experiment(path, count, runs_dir=runs_dir)
        seconds.append(time.perf_counter() - start)
        outcomes.append([_without_time(result.metrics) for result in results])
    timing = {
        "experiment": experiment.id,
        "cpu_count": os.cpu_count(),
        "runs": len(outcomes[0]),
        "workers": list(workers),
        "seconds": seconds,
        "speedup": [seconds[0] / value for value in seconds],
        "identical_results": all(outcome == outcomes[0] for outcome in outcomes),
    }
    (runs_dir / experiment.id / TIMING).write_text(
        json.dumps(timing, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return timing


def plot_speedup(timing: Mapping[str, Any], path: Path) -> None:
    figure = Figure(figsize=(7, 3.2), dpi=DPI, facecolor=SURFACE, layout="constrained")
    times, gains = figure.subplots(1, 2)
    labels = [str(count) for count in timing["workers"]]
    titles = (f"Temps total pour {timing['runs']} runs (s)", "Accélération")
    for axes, values, color, title in zip(
        (times, gains), (timing["seconds"], timing["speedup"]), SERIES, titles, strict=False
    ):
        axes.set_facecolor(SURFACE)
        axes.spines[["top", "right"]].set_visible(False)
        axes.spines[["left", "bottom"]].set_color(AXIS)
        axes.tick_params(colors=AXIS, labelcolor=INK_SOFT)
        axes.set_axisbelow(True)
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.bar(labels, values, width=0.55, color=color)
        axes.set_title(title, loc="left", color=INK, fontsize=10)
        axes.set_xlabel("workers", color=INK_SOFT)
        for column, value in enumerate(values):
            axes.text(column, value, f"{value:.1f}", ha="center", va="bottom", color=INK_SOFT)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time an experiment with several worker counts.")
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    try:
        timing = benchmark(args.experiment, args.workers, args.runs)
    except (ExperimentError, AnalyzerError, ConfigError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    prefix = timing["experiment"].split("_")[0]
    plot_speedup(timing, args.figures / f"{prefix}_speedup.png")
    for count, seconds in zip(timing["workers"], timing["seconds"], strict=True):
        print(f"{count} worker(s): {seconds:.1f} s")
    print(f"identical results: {timing['identical_results']}")
    return 0


def _without_time(metrics: Mapping[str, Any]) -> Any:
    if isinstance(metrics, Mapping):
        return {k: _without_time(v) for k, v in metrics.items() if "seconds" not in k}
    return metrics


if __name__ == "__main__":
    sys.exit(main())
