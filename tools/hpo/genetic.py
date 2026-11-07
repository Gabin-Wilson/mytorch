import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tools.hpo.space import Param, Space, SpaceError
from tools.hpo.trial import (
    Candidate,
    Evaluate,
    Search,
    TrialResult,
    method_table,
    search_cli,
)

METHOD = "genetic"
KEYS = (
    "id",
    "seed",
    "population",
    "elites",
    "tournament",
    "crossover_rate",
    "mutation_rate",
    "mutation_scale",
)
# Extra mutations allowed to turn a child equal to an individual already trained into a new one.
NOVELTY_ATTEMPTS = 20


@dataclass(frozen=True)
class GeneticSettings:
    id: str
    seed: int
    population: int
    elites: int
    tournament: int
    crossover_rate: float
    mutation_rate: float
    mutation_scale: float
    # Derived from the budget: trials = population + generations x (population - elites).
    generations: int


def genetic_settings(search: Search) -> GeneticSettings:
    table = method_table(search, METHOD, KEYS)
    size = table.get("population")
    if not _whole(size) or size < 2:
        raise SpaceError("invalid or missing genetic.population (at least 2)")
    checks = {
        "elites": lambda v: _whole(v) and 0 <= v < size,
        "tournament": lambda v: _whole(v) and 1 <= v <= size,
        "crossover_rate": lambda v: _number(v) and 0 <= v <= 1,
        "mutation_rate": lambda v: _number(v) and 0 <= v <= 1,
        "mutation_scale": lambda v: _number(v) and v > 0,
    }
    for key, check in checks.items():
        if not check(table.get(key)):
            raise SpaceError(f"invalid or missing genetic.{key}")
    children, extra = size - table["elites"], search.trials - size
    if extra <= 0 or extra % children:
        raise SpaceError(
            f"genetic: search.trials - population ({extra}) must be a positive multiple of"
            f" population - elites ({children}), so that both methods get the same budget"
        )
    values = {key: table[key] for key in KEYS}
    return GeneticSettings(**values, generations=extra // children)


def tournament(
    population: Sequence[TrialResult], size: int, rng: np.random.Generator
) -> TrialResult:
    picks = sorted(int(i) for i in rng.choice(len(population), size=size, replace=False))
    return max((population[i] for i in picks), key=lambda result: result.score)


def crossover(
    first: Mapping[str, Any], second: Mapping[str, Any], rng: np.random.Generator
) -> dict[str, Any]:
    # Uniform crossover: each gene comes from either parent with the same probability.
    return {name: (first if rng.random() < 0.5 else second)[name] for name in first}


def mutate_value(param: Param, value: Any, scale: float, rng: np.random.Generator) -> Any:
    if param.kind == "categorical":
        others = [choice for choice in param.choices if choice != value]
        return others[int(rng.integers(len(others)))] if others else value
    if param.kind == "uniform" and param.step:
        # At least one step on the grid, in either direction, bounced back inside the bounds.
        steps = max(1, round(abs(rng.normal(0, scale * (param.grid_size - 1)))))
        moved = value + param.step * steps * (1 if rng.random() < 0.5 else -1)
        if not param.low <= moved <= param.high:
            moved = 2 * value - moved
        return param.snap(moved)
    if param.kind == "log_uniform":
        spread = scale * math.log(param.high / param.low)
        return param.snap(math.exp(math.log(value) + rng.normal(0, spread)))
    return param.snap(value + rng.normal(0, scale * (param.high - param.low)))


def mutate(
    params: Mapping[str, Any], space: Space, rate: float, scale: float, rng: np.random.Generator
) -> dict[str, Any]:
    child = dict(params)
    for param in space.params:
        if rng.random() < rate:
            child[param.name] = mutate_value(param, child[param.name], scale, rng)
    return child


def offspring(
    population: Sequence[TrialResult],
    settings: GeneticSettings,
    space: Space,
    rng: np.random.Generator,
    seen: set[str],
) -> dict[str, Any]:
    first = tournament(population, settings.tournament, rng)
    second = tournament(population, settings.tournament, rng)
    if rng.random() < settings.crossover_rate:
        child = crossover(first.params, second.params, rng)
    else:
        child = dict(first.params)
    child = mutate(child, space, settings.mutation_rate, settings.mutation_scale, rng)
    movable = [p for p in space.params if p.kind != "categorical" or len(p.choices) > 1]
    for _ in range(NOVELTY_ATTEMPTS):
        if genome(child) not in seen:
            return child
        # The same genes would only repeat a training already done: one gene is moved.
        param = movable[int(rng.integers(len(movable)))]
        child[param.name] = mutate_value(param, child[param.name], settings.mutation_scale, rng)
    raise SpaceError("genetic: no new child found, the space may be too small")


def genetic_search(
    search: Search, settings: GeneticSettings, evaluate: Evaluate
) -> list[TrialResult]:
    rng = np.random.default_rng(settings.seed)
    first = [
        Candidate(i, _name(0, i), 0, search.space.sample(rng))
        for i in range(1, settings.population + 1)
    ]
    population = evaluate(first)
    trials = list(population)
    seen = {genome(result.params) for result in population}
    for generation in range(1, settings.generations + 1):
        elites = survivors(population, settings.elites)
        children = []
        for number in range(1, settings.population - settings.elites + 1):
            params = offspring(population, settings, search.space, rng, seen)
            seen.add(genome(params))
            index = len(trials) + number
            children.append(Candidate(index, _name(generation, number), generation, params))
        results = evaluate(children)
        trials += results
        population = elites + results
    return trials


def survivors(population: Sequence[TrialResult], elites: int) -> list[TrialResult]:
    # Elitism: the best individuals stay in the population without a new training.
    return sorted(population, key=lambda result: -result.score)[:elites]


def genome(params: Mapping[str, Any]) -> str:
    return json.dumps(dict(params), sort_keys=True)


def main(argv: Sequence[str] | None = None) -> int:
    return search_cli(
        argv, "Genetic algorithm over the space of an HPO file.", genetic_settings, genetic_search
    )


def _name(generation: int, number: int) -> str:
    return f"g{generation}_{number:02d}"


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


if __name__ == "__main__":
    sys.exit(main())
