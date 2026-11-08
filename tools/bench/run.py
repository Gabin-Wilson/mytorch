import argparse
import json
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from analyzer.chessfile import read_chessfile
from analyzer.errors import AnalyzerError
from analyzer.training import train_network
from my_torch import backend
from my_torch.checkpoint import read_meta
from my_torch.config import ConfigError, merge, parse_config
from my_torch.defaults import BACKENDS, DEFAULT_BACKEND
from my_torch.network import build_network
from my_torch.serialization import LoadedNetwork, save
from tools.bench.evaluate import evaluate_loaded
from tools.data.cache import CACHE_DIR, eval_data, training_data
from tools.data.extract import EXIT_ERROR
from tools.data.split import MANIFEST, SPLITS_DIR

RUNS_DIR = Path("runs")
EXPERIMENT_KEYS = ("id", "base", "seeds", "eval_test", "train_fraction", "max_epochs")
DEFAULTS = {"eval_test": False, "train_fraction": 1.0, "max_epochs": 0}
# Experiment settings a variant may change, as in: [variants.small] experiment.train_fraction = 0.1
SETTINGS = "experiment"
VARIANT_KEYS = ("train_fraction", "max_epochs", "backend")
# Seed of the stratified subset drawn when train_fraction is below 1, the same for every run.
SUBSET_SEED = 0
MODEL = "model.nn"
METRICS = "metrics.json"
# Training state saved after each epoch, removed once the run is written.
CHECKPOINT = "checkpoint.npz"


class ExperimentError(Exception):
    pass


@dataclass(frozen=True)
class Experiment:
    id: str
    base: Path
    seeds: tuple[int, ...]
    eval_test: bool
    train_fraction: float
    max_epochs: int
    variants: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class Job:
    experiment: str
    variant: str
    seed: int
    config: Mapping[str, Any]
    eval_test: bool
    train_fraction: float
    splits_dir: Path
    output: Path
    cache_dir: Path
    backend: str = DEFAULT_BACKEND
    # Keep a finished run, resume an interrupted one from its checkpoint.
    resume: bool = False


@dataclass(frozen=True)
class RunResult:
    experiment: str
    variant: str
    seed: int
    directory: Path
    metrics: Mapping[str, Any]


def load_experiment(path: str | Path) -> Experiment:
    try:
        with Path(path).open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ExperimentError(f"{path}: {error}") from None
    unknown = sorted(set(data) - {"experiment", "variants"})
    head = {**DEFAULTS, **data.get("experiment", {})}
    unknown += [f"experiment.{key}" for key in sorted(set(head) - set(EXPERIMENT_KEYS))]
    if unknown:
        raise ExperimentError(f"{path}: unknown entry {unknown[0]}")
    variants = data.get("variants", {})
    problems = [
        (not isinstance(head.get("id"), str) or not head.get("id"), "experiment.id"),
        (not isinstance(head.get("base"), str), "experiment.base"),
        (not _int_list(head.get("seeds")), "experiment.seeds"),
        (not isinstance(head["eval_test"], bool), "experiment.eval_test"),
        (not _fraction(head["train_fraction"]), "experiment.train_fraction"),
        (not _count(head["max_epochs"]), "experiment.max_epochs"),
        (not variants or not all(isinstance(v, dict) for v in variants.values()), "variants"),
    ]
    for failed, key in problems:
        if failed:
            raise ExperimentError(f"{path}: invalid or missing {key}")
    for name, overrides in variants.items():
        _check_settings(path, name, overrides.get(SETTINGS, {}))
    return Experiment(
        head["id"],
        Path(head["base"]),
        tuple(head["seeds"]),
        head["eval_test"],
        float(head["train_fraction"]),
        head["max_epochs"],
        variants,
    )


def plan_jobs(
    experiment: Experiment,
    splits_dir: Path = SPLITS_DIR,
    runs_dir: Path = RUNS_DIR,
    cache_dir: Path = CACHE_DIR,
    backend_name: str = DEFAULT_BACKEND,
    resume: bool = False,
) -> list[Job]:
    try:
        with experiment.base.open("rb") as handle:
            base = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ExperimentError(f"base {experiment.base}: {error}") from None
    jobs = []
    for variant, overrides in experiment.variants.items():
        settings = {
            "train_fraction": experiment.train_fraction,
            "max_epochs": experiment.max_epochs,
            "backend": backend_name,
            **overrides.get(SETTINGS, {}),
        }
        changes = {key: value for key, value in overrides.items() if key != SETTINGS}
        for seed in experiment.seeds:
            config = merge(base, changes)
            training = config.setdefault("training", {})
            training["seed"] = seed
            if settings["max_epochs"]:
                training["epochs"] = min(training.get("epochs", 0), settings["max_epochs"])
            try:
                parse_config(config)
            except ConfigError as error:
                raise ExperimentError(f"variant {variant}: {error}") from None
            output = runs_dir / experiment.id / f"{variant}_s{seed}"
            jobs.append(
                Job(
                    experiment.id,
                    variant,
                    seed,
                    config,
                    experiment.eval_test,
                    float(settings["train_fraction"]),
                    splits_dir,
                    output,
                    cache_dir,
                    settings["backend"],
                    resume,
                )
            )
    return jobs


def run_job(job: Job) -> RunResult:
    finished = _finished(job)
    if finished is not None:
        return finished
    checkpoint = job.output / CHECKPOINT
    if not job.resume:
        checkpoint.unlink(missing_ok=True)
    earlier = _checkpoint_seconds(checkpoint)
    # Each run sets its backend first: the network is built with it, the data stays on the host.
    backend.use(job.backend)
    config = parse_config(job.config)
    metadata = config.metadata
    train = training_data(job.splits_dir / "train.txt", metadata, job.seed, job.cache_dir)
    train = subset(train, job.train_fraction)
    val = eval_data(job.splits_dir / "val.txt", metadata, job.cache_dir)
    network = build_network(config.network, np.random.default_rng(job.seed), metadata)
    loaded = LoadedNetwork(network, config.training, network.metadata, job.seed)
    job.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    network, history = train_network(loaded, train, val, checkpoint=checkpoint)
    seconds = time.perf_counter() - start + earlier
    best = history.epochs[history.best_epoch - 1]
    trained = {"epochs": len(history.epochs), "best_val_accuracy": best.val_accuracy}
    save(job.output / MODEL, network, config.training, seed=job.seed, trained=trained)
    scores = {
        name: evaluate_loaded(loaded, read_chessfile(job.splits_dir / f"{name}.txt", True))
        for name in (("val", "test") if job.eval_test else ("val",))
    }
    metrics = {
        "experiment": job.experiment,
        "variant": job.variant,
        "seed": job.seed,
        "split_fingerprint": json.loads((job.splits_dir / MANIFEST).read_text())["fingerprint"],
        "backend": job.backend,
        "params": network.param_count(),
        "train_size": len(train[1]),
        "epochs": len(history.epochs),
        "best_epoch": history.best_epoch,
        "stopped_early": history.stopped_early,
        "train_seconds": seconds,
        "seconds_per_epoch": seconds / len(history.epochs),
        **{name: score.to_dict() for name, score in scores.items()},
    }
    _write_json(job.output / "config.json", job.config)
    _write_json(job.output / "history.json", history.to_dict())
    _write_json(job.output / METRICS, metrics)
    checkpoint.unlink(missing_ok=True)
    return RunResult(job.experiment, job.variant, job.seed, job.output, metrics)


def _finished(job: Job) -> RunResult | None:
    path = job.output / METRICS
    if not job.resume or not path.exists():
        return None
    saved = json.loads((job.output / "config.json").read_text(encoding="utf-8"))
    if saved != json.loads(json.dumps(job.config)):
        raise ExperimentError(
            f"{job.output}: trained with another config, remove it or run without --resume"
        )
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return RunResult(job.experiment, job.variant, job.seed, job.output, metrics)


def _checkpoint_seconds(path: Path) -> float:
    # Training time of the epochs done before an interruption, kept in the time of the run.
    if not path.exists():
        return 0.0
    return sum(log["seconds"] for log in read_meta(path)["logs"])


def run_experiment(
    path: str | Path,
    workers: int = 1,
    splits_dir: Path = SPLITS_DIR,
    runs_dir: Path = RUNS_DIR,
    cache_dir: Path = CACHE_DIR,
    backend_name: str = DEFAULT_BACKEND,
    resume: bool = False,
) -> list[RunResult]:
    # Imported here because tools.bench.parallel builds on this module.
    from tools.bench.parallel import run_many

    experiment = load_experiment(path)
    jobs = plan_jobs(experiment, splits_dir, runs_dir, cache_dir, backend_name, resume)
    return run_many(jobs, workers)


def subset(data: tuple[np.ndarray, np.ndarray], fraction: float) -> tuple[np.ndarray, np.ndarray]:
    if fraction >= 1:
        return data
    features, labels = data
    rng = np.random.default_rng(SUBSET_SEED)
    kept = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        kept.append(rng.permutation(members)[: round(len(members) * fraction)])
    rows = np.sort(np.concatenate(kept))
    return features[rows], labels[rows]


def summary(result: RunResult) -> str:
    val = result.metrics["val"]
    return (
        f"{result.experiment} {result.variant} s{result.seed}: val accuracy {val['accuracy']:.4f}"
        f", macro F1 {val['macro_f1']:.4f}, {result.metrics['epochs']} epochs"
        f" in {result.metrics['train_seconds']:.0f} s"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run every variant and seed of an experiment.")
    parser.add_argument("experiment", type=Path)
    parser.add_argument(
        "--workers", type=int, default=1, help="runs in parallel, 1 BLAS thread each"
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default=DEFAULT_BACKEND,
        help="array library of the runs (cupy computes on the GPU and is optional)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the finished runs and resume the interrupted ones from their checkpoint",
    )
    args = parser.parse_args(argv)
    try:
        results = run_experiment(
            args.experiment, args.workers, backend_name=args.backend, resume=args.resume
        )
        for result in results:
            print(summary(result), flush=True)
    except (ExperimentError, AnalyzerError, ConfigError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


def _check_settings(path: str | Path, variant: str, settings: Any) -> None:
    prefix = f"variants.{variant}.{SETTINGS}"
    if not isinstance(settings, dict):
        raise ExperimentError(f"{path}: invalid {prefix}")
    unknown = sorted(set(settings) - set(VARIANT_KEYS))
    if unknown:
        raise ExperimentError(f"{path}: unknown entry {prefix}.{unknown[0]}")
    checks = {"train_fraction": _fraction, "max_epochs": _count, "backend": BACKENDS.__contains__}
    for key, value in settings.items():
        if not checks[key](value):
            raise ExperimentError(f"{path}: invalid {prefix}.{key}")


def _int_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_count(seed) for seed in value)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _fraction(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 < value <= 1


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
