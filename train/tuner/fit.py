"""Fits the scale K and the piece-square tables to game results by Newton's method.

A position with evaluation e from the side to move and result r (0, 0.5 or 1) has the loss
-r * log(p) - (1 - r) * log(1 - p) with p = sigmoid(e / K). This is convex in 1 / K, and with fixed K
in the tables, since e is linear in them. Convex alone does not mean one optimum: a constant added to
all king entries of a phase changes no loss. With the prior around the present tables there is exactly
one, found without a learning rate, a random order or a seed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import NamedTuple

import numpy as np

from data.loader import Batch
from tuner.hce import ENTRIES, MAX_PHASE, features
from tuner.tables import SHAPE

# The stop rule (docs/decisions.md D-047), fixed before any run.
DECREASE_PER_GAME = 1e-9
LARGEST_CHANGE = 0.01  # centipawns
MAX_ITERATIONS = 50
MAX_HALVINGS = 20

START_K = 400.0  # only where the search for K begins; the loss in 1 / K has one minimum

# No pawn can stand on its first or last rank, so no game says anything about these entries.
FREE = np.ones(SHAPE, dtype=bool)
FREE[:, 0, :8] = FREE[:, 0, 56:] = False
FREE = FREE.ravel()


class FitError(ValueError):
    """The fit did not meet the stop rule. There is no result to use."""


class Derivatives(NamedTuple):
    value: float
    gradient: np.ndarray
    hessian: np.ndarray


class Minimum(NamedTuple):
    point: np.ndarray
    value: float
    iterations: int


class TableFit(NamedTuple):
    tables: np.ndarray  # float64, not rounded
    objective: float
    iterations: int


def cross_entropy(evaluation: np.ndarray, result: np.ndarray, k: float) -> np.ndarray:
    z = evaluation / k
    # log(1 + exp(z)) - r * z, the same loss without the logarithm of a p that rounds to 0 or 1.
    return np.logaddexp(0, z) - result * z


def probability(evaluation: np.ndarray, k: float) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -evaluation / k))


def minimise(
    objective: Callable[[np.ndarray], Derivatives],
    start: np.ndarray,
    games: int,
    change: Callable[[np.ndarray, np.ndarray], float],
) -> Minimum:
    """Newton's method. `change(point, step)` is the size of a step in centipawns.

    Converged when the Newton step at the present point promises less than DECREASE_PER_GAME per
    game and changes nothing by LARGEST_CHANGE. That last step is not taken. Its gain can be smaller
    than the rounding error of the summed loss, and then no comparison of losses could confirm it.
    """
    point = start
    here = objective(point)
    for iteration in range(MAX_ITERATIONS + 1):
        _require_finite(here)
        try:
            step = -np.linalg.solve(here.hessian, here.gradient)
        except np.linalg.LinAlgError as error:
            raise FitError(f"the second derivatives have no inverse: {error}") from error
        # Where the quadratic model of the loss has its minimum, it is lower by this much.
        decrease = -float(here.gradient @ step) / 2
        size = change(point, step)
        if decrease / games < DECREASE_PER_GAME and size < LARGEST_CHANGE:
            return Minimum(point, here.value, iteration)
        if iteration == MAX_ITERATIONS:
            break
        for _ in range(MAX_HALVINGS + 1):
            there = objective(point + step)
            _require_finite(there)
            if there.value < here.value:
                break
            step = step / 2
        else:
            raise FitError(f"no decrease of the objective after {MAX_HALVINGS} halvings")
        point, here = point + step, there
    raise FitError(f"not converged after {MAX_ITERATIONS} iterations: last step {size:g} cp")


def _require_finite(at: Derivatives) -> None:
    if not all(np.isfinite(part).all() for part in at):
        raise FitError("the objective or its derivatives are not finite")


def fit_k(evaluation: np.ndarray, result: np.ndarray, games: int) -> float:
    """The K with the lowest summed loss for fixed evaluations. Fitted as x = 1 / K, in which the loss
    is convex."""
    evaluation = evaluation.astype(np.float64)
    _require_k(evaluation, result)
    per_game = games / len(evaluation)  # see TableObjective

    def objective(x: np.ndarray) -> Derivatives:
        z = evaluation * x[0]
        p = np.exp(-np.logaddexp(0, -z))
        value = (np.logaddexp(0, z) - result * z).sum()
        slope = ((p - result) * evaluation).sum()
        bend = (p * (1 - p) * evaluation**2).sum()
        return Derivatives(
            per_game * value, per_game * np.array([slope]), per_game * np.array([[bend]])
        )

    def change(x: np.ndarray, step: np.ndarray) -> float:
        # The minimum is at a positive x, but a step can pass 0 on the way. K has no meaning there.
        if x[0] <= 0 or x[0] + step[0] <= 0:
            return np.inf
        return abs(1 / (x[0] + step[0]) - 1 / x[0])

    return float(1 / minimise(objective, np.array([1 / START_K]), games, change).point[0])


def _require_k(evaluation: np.ndarray, result: np.ndarray) -> None:
    """Raises unless the loss has its minimum at a finite x = 1 / K above 0. Without this, Newton's
    method can creep towards an infinite x and meet the stop rule on the way."""
    # The slope of the loss at x = 0, where every p is 1/2, is the negative of this sum. The loss is
    # convex, so its minimum is above 0 only if it falls there.
    if not ((result - 0.5) * evaluation).sum() > 0:
        raise FitError("no K: the results do not follow the evaluation")
    # For large x a record's loss tends to 0 if the better side won and grows without bound if it
    # did not. If all won, the loss falls forever, and one record that grows is enough to stop it.
    # A record with evaluation 0 has the same loss for every x.
    decided = evaluation != 0
    if np.array_equal(result[decided], evaluation[decided] > 0):
        raise FitError("no K: the better side won every game")


class TableObjective:
    """(sum of the losses) / c + sum of (w - w0)^2 / (2 * s^2), as a function of all 768 entries.

    c is the mean number of records per game. The records of a game share its result, so a game
    counts about as much as one independent observation, not as many as it has records. Dividing by c
    gives the data the weight of the number of games. Without it the prior would be too weak by that
    factor.
    """

    def __init__(
        self,
        batches: Callable[[], Iterable[Batch]],
        games: int,
        k: float,
        prior: np.ndarray,
        width: float,
    ):
        self.batches, self.games, self.k = batches, games, k
        self.prior, self.width = np.asarray(prior, dtype=np.float64).ravel(), width

    def data(self, tables: np.ndarray) -> tuple[Derivatives, int]:
        """The summed loss, its derivatives and the number of records: one pass over the data."""
        value, records = 0.0, 0
        gradient = np.zeros((2, ENTRIES))
        hessian = np.zeros((2, ENTRIES, 2, ENTRIES))
        # Summed batch by batch, so the memory needed does not grow with the data.
        for batch in self.batches():
            found = features(batch)
            evaluation = found.evaluate(tables)
            result = batch.result.astype(np.float64)
            value += float(cross_entropy(evaluation, result, self.k).sum())
            records += len(result)
            p = probability(evaluation, self.k)
            slope = (p - result) / self.k
            bend = p * (1 - p) / self.k**2
            # A midgame and an endgame entry see the same signs and differ in the weight only, so
            # three products of 384 columns do the work of one with 768.
            weights = (found.phase / MAX_PHASE, 1 - found.phase / MAX_PHASE)
            for i, a in enumerate(weights):
                gradient[i] += found.signs.T @ (slope * a)
                for j, b in enumerate(weights[: i + 1]):
                    hessian[i, :, j] += found.signs.T @ (found.signs * (bend * a * b)[:, None])
        hessian[0, :, 1] = hessian[1, :, 0].T
        size = 2 * ENTRIES
        return Derivatives(value, gradient.ravel(), hessian.reshape(size, size)), records

    def __call__(self, tables: np.ndarray) -> Derivatives:
        data, records = self.data(tables)
        per_game = self.games / records
        away = tables.ravel() - self.prior
        precision = 1 / self.width**2
        return Derivatives(
            per_game * data.value + precision * float(away @ away) / 2,
            per_game * data.gradient + precision * away,
            per_game * data.hessian + precision * np.eye(len(away)),
        )


def fit_tables(
    batches: Callable[[], Iterable[Batch]],
    games: int,
    k: float,
    prior: np.ndarray,
    width: float,
    start: np.ndarray | None = None,
) -> TableFit:
    """The tables with the lowest objective. `batches()` gives all positions, anew on each call."""
    objective = TableObjective(batches, games, k, prior, width)

    def everywhere(free: np.ndarray) -> np.ndarray:
        tables = objective.prior.copy()
        tables[FREE] = free
        return tables

    def on_free(free: np.ndarray) -> Derivatives:
        at = objective(everywhere(free))
        return Derivatives(at.value, at.gradient[FREE], at.hessian[np.ix_(FREE, FREE)])

    first = objective.prior if start is None else np.asarray(start, dtype=np.float64).ravel()
    found = minimise(on_free, first[FREE], games, lambda _, step: float(np.abs(step).max()))
    return TableFit(everywhere(found.point).reshape(SHAPE), found.value, found.iterations)
