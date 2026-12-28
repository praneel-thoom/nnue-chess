"""Pins the identity behind the held-out set (D-034): a run seeded S + N * kGamma plays games N, N + 1,
... of the sequence that seed S starts. The formula is written out here, not read from the engine; the
known values below are those of tests/unit/datagen_rng_test.cpp, so both are checked against the same
numbers."""

from __future__ import annotations

import pytest

MASK = 2**64 - 1
GAMMA = 0x9E3779B97F4A7C15

SHARD_SEED = 20261226
HELDOUT_FIRST_GAME = 2**40
HELDOUT_SEED = 5367187945683233130


def game_seed(run_seed: int, index: int) -> int:
    """game_seed of src/datagen/rng.hpp: one splitmix64 step from state run_seed + index * kGamma.
    Python integers do not wrap, so every sum and product is reduced modulo 2^64."""
    z = (run_seed + index * GAMMA + GAMMA) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


@pytest.mark.parametrize(
    ("run_seed", "index", "expected"),
    [
        (0, 0, 0xE220A8397B1DCDAF),
        (0, 65536, 0xA5535D75DD6E7A02),
        (20261224, 1, 0xEF6AE4C49C8CC2EB),
        (20261224, 1000000, 0x4311232BA9955E57),
    ],
)
def test_game_seed_matches_the_engine(run_seed, index, expected):
    assert game_seed(run_seed, index) == expected


def test_heldout_seed_value():
    assert (SHARD_SEED + HELDOUT_FIRST_GAME * GAMMA) & MASK == HELDOUT_SEED


@pytest.mark.parametrize("first", [0, 1, 1000, HELDOUT_FIRST_GAME])
@pytest.mark.parametrize("index", [0, 1, 13499, 2**20])
def test_offset_run_seed_continues_the_sequence(first, index):
    offset_seed = (SHARD_SEED + first * GAMMA) & MASK
    assert game_seed(offset_seed, index) == game_seed(SHARD_SEED, first + index)
