import argparse
import json
import multiprocessing
import sys
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.errors import AnalyzerError
from my_torch.config import ConfigError, parse_config
from my_torch.defaults import BACKENDS, DEFAULT_BACKEND
from tools.bench.parallel import single_thread_blas
from tools.bench.report import number
from tools.bench.run import RUNS_DIR, ExperimentError, Job, RunResult, run_job
from tools.data.cache import CACHE_DIR
from tools.data.extract import EXIT_ERROR
from tools.data.split import SPLITS_DIR
from tools.hpo.space import Space, SpaceError, build_config, hidden_units, parse_space

SECTIONS = ("search", "budget", "template", "params", "random", "genetic")
METHODS = ("random", "genetic")
SEARCH_KEYS = ("base", "seed", "trials")
BUDGET_KEYS = ("train_fraction", "max_epochs")
JOURNAL = "trials.jsonl"
# Template parameters shown as a single "layers" column in the tables.
SHAPE_PARAMS = ("depth", "width", "taper")


@dataclass(frozen=True)
class Budget:
    train_fraction: float
    max_epochs: int


@dataclass(frozen=True)
class Search:
    base: Mapping[str, Any]
    space: Space
    # Training seed of every trial: two trials differ by their parameters only.
    seed: int
    trials: int
    budget: Budget
    methods: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class Candidate:
    index: int
    name: str
    generation: int
    params: Mapping[str, Any]


@dataclass(frozen=True)
class TrialResult:
    index: int
    name: str
    generation: int
    params: Mapping[str, Any]
    score: float
    macro_f1: float
    epochs: int
    best_epoch: int
    seconds: float
    param_count: int
    directory: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Trains a batch of candidates and returns their results in the same order.
Evaluate = Callable[[Sequence[Candidate]], list[TrialResult]]


def load_search(path: str | Path) -> Search:
    try:
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SpaceError(f"{path}: {error}") from None
    try:
        return _parse_search(data)
    except SpaceError as error:
        raise SpaceError(f"{path}: {error}") from None


def run_trial(
    params: Mapping[str, Any],
    budget: Budget,
    seed: int,
    *,
    search: Search,
    name: str,
    runs_dir: Path,
    backend_name: str = DEFAULT_BACKEND,
    splits_dir: Path = SPLITS_DIR,
    cache_dir: Path = CACHE_DIR,
) -> TrialResult:
    # Scored on the validation split; the test split is never evaluated during a search.
    config = trial_config(search, params, budget, seed)
    output = runs_dir / f"{name}_s{seed}"
    job = Job(
        runs_dir.name,
        name,
        seed,
        config,
        False,
        budget.train_fraction,
        splits_dir,
        output,
        cache_dir,
        backend_name,
    )
    return _from_run(run_job(job), params)


def trial_config(
    search: Search, params: Mapping[str, Any], budget: Budget, seed: int
) -> dict[str, Any]:
    config = build_config(search.base, params, search.space)
    training = config["training"]
    training["seed"] = seed
    if budget.max_epochs:
        training["epochs"] = min(training.get("epochs", budget.max_epochs), budget.max_epochs)
    return config


@dataclass(frozen=True)
class Runner:
    search: Search
    directory: Path
    workers: int = 1
    backend_name: str = DEFAULT_BACKEND
    splits_dir: Path = SPLITS_DIR
    cache_dir: Path = CACHE_DIR

    @property
    def journal(self) -> Path:
        return self.directory / JOURNAL

    def evaluate(
        self,
        candidates: Sequence[Candidate],
        report: Callable[[TrialResult], None] = lambda result: None,
    ) -> list[TrialResult]:
        # Trials already in the journal are read back, so an interrupted search resumes.
        done = read_journal(self.journal)
        for candidate in candidates:
            known = done.get(candidate.name)
            if known is not None and dict(known.params) != dict(candidate.params):
                raise SpaceError(f"{self.journal}: trial {candidate.name} has other parameters")
        pending = [(self, candidate) for candidate in candidates if candidate.name not in done]
        for result in _results(pending, self.workers):
            append_journal(self.journal, result)
            done[result.name] = result
            report(result)
        return [done[candidate.name] for candidate in candidates]


def read_journal(path: Path) -> dict[str, TrialResult]:
    if not path.exists():
        return {}
    results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            result = TrialResult(**json.loads(line))
            results[result.name] = result
    return results


def load_journal(directory: Path) -> list[TrialResult]:
    results = sorted(read_journal(directory / JOURNAL).values(), key=lambda r: r.index)
    if not results:
        raise ValueError(f"no trial found in {directory / JOURNAL}")
    return results


def append_journal(path: Path, result: TrialResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result.to_dict()) + "\n")


def layers_text(params: Mapping[str, Any], space: Space) -> str:
    return "-".join(str(units) for units in hidden_units(params, space))


def summary(result: TrialResult, space: Space) -> str:
    layers = layers_text(result.params, space)
    return (
        f"{result.name}: val accuracy {result.score:.4f}, layers {layers}"
        f", {result.epochs} epochs in {result.seconds:.0f} s"
    )


def markdown(results: Sequence[TrialResult], space: Space, top: int = 0) -> str:
    shown = [p for p in space.params if p.name not in SHAPE_PARAMS and _varies(p)]
    generations = any(result.generation for result in results)
    header = ["Essai", *(["Génération"] if generations else [])]
    header += ["Exactitude val (%)", "F1 macro val (%)", "Couches", *[p.name for p in shown]]
    header += ["Époques", "Paramètres"]
    ranked = sorted(results, key=lambda result: -result.score)
    rows = []
    for result in ranked[:top] if top else ranked:
        row = [result.name, *([str(result.generation)] if generations else [])]
        row += [_percent(result.score), _percent(result.macro_f1)]
        row.append(layers_text(result.params, space))
        row += [_value(result.params[p.name]) for p in shown]
        row += [str(result.epochs), number(result.param_count)]
        rows.append(row)
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def method_table(search: Search, method: str, keys: Sequence[str]) -> Mapping[str, Any]:
    table = search.methods[method]
    unknown = sorted(set(table) - set(keys))
    if unknown:
        raise SpaceError(f"{method}.{unknown[0]}: unknown entry")
    if not isinstance(table.get("id"), str) or not table.get("id"):
        raise SpaceError(f"invalid or missing {method}.id")
    if not _count(table.get("seed")):
        raise SpaceError(f"invalid or missing {method}.seed")
    return table


def search_cli(
    argv: Sequence[str] | None,
    description: str,
    settings_of: Callable[[Search], Any],
    search_with: Callable[[Search, Any, Evaluate], list[TrialResult]],
) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("space", type=Path, help="experiments/hpo_space.toml")
    parser.add_argument(
        "--workers", type=int, default=1, help="trials at a time, 1 BLAS thread each"
    )
    parser.add_argument(
        "--backend", choices=BACKENDS, default=DEFAULT_BACKEND, help="cupy trains on the GPU"
    )
    parser.add_argument("--top", type=int, default=0, help="rows of the table, 0 for every trial")
    args = parser.parse_args(argv)
    try:
        search = load_search(args.space)
        settings = settings_of(search)
        runner = Runner(
            search, RUNS_DIR / settings.id, args.workers, args.backend, SPLITS_DIR, CACHE_DIR
        )

        def report(result: TrialResult) -> None:
            print(summary(result, search.space), flush=True)

        results = search_with(search, settings, lambda batch: runner.evaluate(batch, report))
        print(markdown(results, search.space, args.top), end="")
    except (SpaceError, ExperimentError, AnalyzerError, ConfigError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


def _parse_search(data: Mapping[str, Any]) -> Search:
    unknown = sorted(set(data) - set(SECTIONS))
    if unknown:
        raise SpaceError(f"{unknown[0]}: unknown section")
    head, budget = data.get("search", {}), data.get("budget", {})
    for section, keys, table in (("search", SEARCH_KEYS, head), ("budget", BUDGET_KEYS, budget)):
        extra = sorted(set(table) - set(keys))
        if extra:
            raise SpaceError(f"{section}.{extra[0]}: unknown entry")
    fraction, epochs = budget.get("train_fraction", 1.0), budget.get("max_epochs", 0)
    problems = [
        (not isinstance(head.get("base"), str), "search.base"),
        (not _count(head.get("seed")), "search.seed"),
        (not _count(head.get("trials")) or not head.get("trials"), "search.trials"),
        (not _number(fraction) or not 0 < fraction <= 1, "budget.train_fraction"),
        (not _count(epochs), "budget.max_epochs"),
    ]
    for failed, key in problems:
        if failed:
            raise SpaceError(f"invalid or missing {key}")
    methods = {method: data.get(method, {}) for method in METHODS}
    if not all(isinstance(table, Mapping) for table in methods.values()):
        raise SpaceError("random and genetic must be tables")
    space = parse_space(data.get("params"), data.get("template", {}))
    base = _load_base(Path(head["base"]))
    budget = Budget(float(fraction), epochs)
    search = Search(base, space, head["seed"], head["trials"], budget, methods)
    # One sampled trial is built and checked, so a wrong key fails before any training.
    try:
        params = space.sample(np.random.default_rng(0))
        parse_config(trial_config(search, params, search.budget, search.seed))
    except (ConfigError, KeyError, TypeError) as error:
        raise SpaceError(f"invalid trial config: {error}") from None
    return search


def _load_base(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            base = tomllib.load(handle)
        parse_config(base)
    except (OSError, tomllib.TOMLDecodeError, ConfigError) as error:
        raise SpaceError(f"search.base {path}: {error}") from None
    return base


def _execute(task: tuple[Runner, Candidate]) -> TrialResult:
    runner, candidate = task
    result = run_trial(
        candidate.params,
        runner.search.budget,
        runner.search.seed,
        search=runner.search,
        name=candidate.name,
        runs_dir=runner.directory,
        backend_name=runner.backend_name,
        splits_dir=runner.splits_dir,
        cache_dir=runner.cache_dir,
    )
    return replace(result, index=candidate.index, generation=candidate.generation)


def _results(tasks: Sequence[tuple[Runner, Candidate]], workers: int) -> Iterator[TrialResult]:
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if workers == 1 or len(tasks) <= 1:
        yield from map(_execute, tasks)
        return
    # As in tools.bench.parallel: fresh interpreters, one BLAS thread each, one trial per process.
    with single_thread_blas():
        context = multiprocessing.get_context("spawn")
        with context.Pool(min(workers, len(tasks)), maxtasksperchild=1) as pool:
            yield from pool.imap_unordered(_execute, tasks, chunksize=1)


def _from_run(run: RunResult, params: Mapping[str, Any]) -> TrialResult:
    metrics = run.metrics
    return TrialResult(
        index=0,
        name=run.variant,
        generation=0,
        params=dict(params),
        score=metrics["val"]["accuracy"],
        macro_f1=metrics["val"]["macro_f1"],
        epochs=metrics["epochs"],
        best_epoch=metrics["best_epoch"],
        seconds=metrics["train_seconds"],
        param_count=metrics["params"],
        directory=run.directory.as_posix(),
    )


def _varies(param: Any) -> bool:
    return param.kind != "categorical" or len(param.choices) > 1


def _percent(value: float) -> str:
    return f"{100 * value:.2f}".replace(".", ",")


def _value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3g}".replace(".", ",")
    return str(value)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
