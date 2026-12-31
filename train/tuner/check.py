"""The overfitting check on held-out games, with its pass threshold (docs/decisions.md D-047)."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

# The tuned tables pass if d + STANDARD_ERRORS * SE < 0. Fixed before the held-out part is read.
STANDARD_ERRORS = 2


class HeldoutCheck(NamedTuple):
    games: int
    records: int
    mean: float  # d, loss with the tuned tables minus loss with the present ones, per record
    standard_error: float
    bound: float  # d + 2 * SE
    passed: bool


def heldout_check(difference: np.ndarray, lengths: np.ndarray) -> HeldoutCheck:
    """`difference` holds each record's loss with the tuned tables minus that with the present ones,
    game after game, and `lengths` the number of records of each game."""
    if (lengths < 1).any() or lengths.sum() != len(difference):
        raise ValueError(f"games of {lengths.sum()} records do not fit {len(difference)} losses")
    games, records = len(lengths), len(difference)
    # Below two games the spread between games is unknown.
    if games < 2:
        return HeldoutCheck(games, records, math.nan, math.nan, math.nan, False)
    # All records of a game share one result, so their losses move together, and counting them as
    # independent would make the error far too small. The games are the independent units. Because
    # they differ in length, d is a ratio of two sums over games, and this is the standard error of
    # such a ratio: it uses how far each game's sum is from d times the game's length.
    with np.errstate(invalid="ignore"):  # inf - inf below gives nan, which fails
        sums = np.add.reduceat(difference, np.cumsum(lengths) - lengths)
        mean = sums.sum() / records
        spread = ((sums - mean * lengths) ** 2).sum()
        error = np.sqrt(games / (games - 1) * spread) / records
        bound = mean + STANDARD_ERRORS * error
    # Strictly below, so equality fails.
    passed = bool(np.isfinite([mean, error, bound]).all() and bound < 0)
    return HeldoutCheck(games, records, float(mean), float(error), float(bound), passed)
