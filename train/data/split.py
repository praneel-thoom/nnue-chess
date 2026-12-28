"""Train, validation and test split by game (INV-D4, D-010, D-036), and the equal-size prefix."""

from __future__ import annotations

import numpy as np

SPLITS = ("train", "val", "test")
PERCENT = (96, 2, 2)
SPLIT_SEED = 20261228

_GAMMA = 0x9E3779B97F4A7C15


def game_hash(games: np.ndarray, seed: int) -> np.ndarray:
    """splitmix64 of (seed + game * kGamma), the formula of game_seed in src/datagen/rng.hpp.
    Array arithmetic on uint64 wraps modulo 2^64, as the engine's does."""
    z = games.astype(np.uint64) * np.uint64(_GAMMA) + np.uint64((seed + _GAMMA) % 2**64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def split_of(games: np.ndarray) -> np.ndarray:
    """The index into SPLITS for each full game index.

    A function of the game index alone, so all records of a game land together, and game i lands in
    the same split in every shard. `games` must be the full index: the stored 16 bits repeat every
    65,536 games.
    """
    percentile = (game_hash(games, SPLIT_SEED) % np.uint64(100)).astype(np.int64)
    return np.searchsorted(np.cumsum(PERCENT), percentile, side="right").astype(np.uint8)


def games_table(games: np.ndarray) -> np.ndarray:
    """One row (full game index, first record, record count) per game, for records in game order."""
    if len(games) == 0:
        return np.empty((0, 3), dtype=np.int64)
    first = np.flatnonzero(np.concatenate([[True], games[1:] != games[:-1]]))
    return np.stack([games[first], first, np.diff(first, append=len(games))], axis=1).astype(
        np.int64
    )


def whole_game_prefix(table: np.ndarray, limit: int) -> tuple[int, int]:
    """The number of games and records in the longest prefix of whole games with at most `limit`
    records."""
    ends = np.cumsum(table[:, 2])
    games = int(np.searchsorted(ends, limit, side="right"))
    return games, int(ends[games - 1]) if games else 0
