import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tools.hpo.trial import (
    Candidate,
    Evaluate,
    Search,
    TrialResult,
    method_table,
    search_cli,
)

METHOD = "random"
KEYS = ("id", "seed")


@dataclass(frozen=True)
class RandomSettings:
    id: str
    # Seed of the draws, not of the trainings.
    seed: int


def random_settings(search: Search) -> RandomSettings:
    table = method_table(search, METHOD, KEYS)
    return RandomSettings(table["id"], table["seed"])


def plan_random(search: Search, settings: RandomSettings) -> list[Candidate]:
    rng = np.random.default_rng(settings.seed)
    digits = len(str(search.trials))
    return [
        Candidate(index, f"t{index:0{digits}d}", 0, search.space.sample(rng))
        for index in range(1, search.trials + 1)
    ]


def random_search(
    search: Search, settings: RandomSettings, evaluate: Evaluate
) -> list[TrialResult]:
    # Every trial is drawn before any training, so the draws never depend on the scores.
    return evaluate(plan_random(search, settings))


def main(argv: Sequence[str] | None = None) -> int:
    return search_cli(
        argv, "Random search over the space of an HPO file.", random_settings, random_search
    )


if __name__ == "__main__":
    sys.exit(main())
