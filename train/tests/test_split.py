"""INV-D4: train, validation and test are split by game. MUT-13 splits by position instead."""

import numpy as np
import pytest
from data_samples import TINY
from test_heldout_seed import game_seed

from data import split

TINY_GAMES = np.array([row[0] for row in TINY])


def test_hash_matches_the_engine_formula():
    games = np.array([0, 1, 1000, 65536, 1000000, 2**40])
    for seed in (0, 20261224, split.SPLIT_SEED):
        assert split.game_hash(games, seed).tolist() == [game_seed(seed, int(g)) for g in games]
    # Two of the values pinned in tests/unit/datagen_rng_test.cpp.
    pinned = [0xE220A8397B1DCDAF, 0xA5535D75DD6E7A02]
    assert split.game_hash(np.array([0, 65536]), 0).tolist() == pinned


def test_every_record_of_a_game_gets_one_split():
    rng = np.random.default_rng(7)
    lengths = rng.integers(1, 90, size=5000)
    games = np.repeat(np.arange(5000) * 13 + 5, lengths)
    parts = split.split_of(games)
    of_game: dict[int, set] = {}
    for game, part in zip(games.tolist(), parts.tolist()):
        of_game.setdefault(game, set()).add(part)
    assert all(len(found) == 1 for found in of_game.values())
    share = np.bincount([next(iter(f)) for f in of_game.values()], minlength=3) / 5000
    assert share == pytest.approx([0.96, 0.02, 0.02], abs=0.01)


def test_split_follows_the_percentages():
    games = np.arange(3000)
    expected = []
    for game in games.tolist():
        value = game_seed(split.SPLIT_SEED, game) % 100
        expected.append(0 if value < 96 else 1 if value < 98 else 2)
    assert split.split_of(games).tolist() == expected
    assert set(expected) == {0, 1, 2}


def test_split_seed_names_and_percentages_are_fixed():
    # Changing any of them would change every dataset (D-036). The order counts: val and test have
    # equal shares, so swapping the names would only swap their contents.
    assert split.SPLIT_SEED == 20261228
    assert split.SPLITS == ("train", "val", "test")
    assert split.PERCENT == (96, 2, 2)


def test_split_depends_only_on_the_game():
    whole = split.split_of(np.arange(2000))
    picked = np.array([1999, 3, 700, 3])
    assert split.split_of(picked).tolist() == whole[picked].tolist()


def test_games_with_equal_stored_ids_are_separate():
    # Games g and g + 65536 store the same 16 bits. Some of these pairs must land in different
    # splits, which a split by the stored id could not produce.
    games = np.arange(2000)
    assert (split.split_of(games) != split.split_of(games + 65536)).any()


def test_games_table_of_the_tiny_shard():
    table = split.games_table(TINY_GAMES)
    assert table.dtype == np.int64
    assert table.tolist() == [
        [10, 0, 3],
        [40010, 3, 2],
        [65546, 5, 2],
        [65547, 7, 2],
        [65550, 9, 5],
    ]
    assert split.games_table(np.array([], dtype=np.int64)).shape == (0, 3)


@pytest.mark.parametrize(
    ("limit", "games", "records"),
    [(14, 5, 14), (99, 5, 14), (13, 4, 9), (9, 4, 9), (8, 3, 7), (3, 1, 3), (2, 0, 0), (0, 0, 0)],
)
def test_equal_size_prefix_ends_on_a_game_boundary(limit, games, records):
    assert split.whole_game_prefix(split.games_table(TINY_GAMES), limit) == (games, records)
