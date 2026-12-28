"""INV-D5: duplicate positions are removed within a shard and the count removed is logged."""

import numpy as np
import pytest
from data_samples import (
    TINY,
    TINY_FIRST,
    TINY_KEPT,
    encode_rows,
    plain_key,
    random_position,
    random_shard,
    split_records,
)

from data import dedup
from data import records as rec


def as_records(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=rec.RECORD)


@pytest.fixture
def tiny():
    records = as_records(encode_rows(TINY))
    games = np.array([row[0] for row in TINY])
    return records, games, dedup.KeyIndex(rec.position_keys(records))


def test_tiny_shard_keeps_the_known_records(tiny):
    records, _, index = tiny
    assert np.flatnonzero(index.kept).tolist() == TINY_KEPT
    assert {int(i): int(index.first[i]) for i in np.flatnonzero(~index.kept)} == TINY_FIRST
    # Record 1 stays with its own labels and clocks; record 3, the later copy, goes.
    kept = records[index.kept]
    assert (kept["score"][1], kept["result"][1], kept["fullmove"][1]) == (500, 2, 40)


def test_tiny_shard_counts(tiny):
    assert dedup.duplicate_counts(*tiny) == {
        "records": 14,
        "distinct": 10,
        "removed": 4,
        "removed_fraction": "0.285714",
        "repeated_keys": 4,
        "largest_multiplicity": 2,
        "removed_result_differs": 1,
        "removed_score_differs": 1,
        "games": 5,
        "games_left_empty": 1,
        # B and C have 3 pieces, D has 6, A has 32.
        "removed_by_pieces": {"2-4": 2, "5-7": 1, "8-15": 0, "16-23": 0, "24-32": 1},
    }


def test_duplicate_within_a_game_is_refused(tiny):
    records, games, index = tiny
    with pytest.raises(ValueError, match="within one game"):
        dedup.duplicate_counts(records, np.zeros_like(games), index)


def test_lookup_finds_the_first_record(tiny):
    records, _, index = tiny
    keys = rec.position_keys(records)
    assert index.lookup(keys).tolist() == [TINY_FIRST.get(i, i) for i in range(14)]
    absent = records[:1].copy()
    absent["state"] ^= 1
    assert index.lookup(rec.position_keys(absent)).tolist() == [-1]


def test_en_passant_on_every_file_is_part_of_the_key():
    board = "4k3/8/8/pPpPpPpP/8/8/8/4K3 w - "
    rows = [(0, f"{board}{ep} 0 35", 0, 1) for ep in ("-", "a6", "c6", "e6", "g6")]
    board = "4k3/8/8/PpPpPpPp/8/8/8/4K3 w - "
    rows += [(1, f"{board}{ep} 0 35", 0, 1) for ep in ("-", "b6", "d6", "f6", "h6")]
    index = dedup.KeyIndex(rec.position_keys(as_records(encode_rows(rows))))
    assert index.kept.all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_agrees_with_a_plain_dictionary(seed):
    rng = np.random.default_rng(seed)
    pool = [random_position(rng) for _ in range(700)]
    # Copies that differ in one bit of the state must stay apart: side to move and castling, then
    # every en passant file, of which only file h (field 8) uses the top bit.
    pool += [(o, p, s ^ 1 << (i % 5)) for i, (o, p, s) in enumerate(pool[:100])]
    pool += [(o, p, s & 31 | f << 5) for o, p, s in pool[:10] for f in range(9) if f != s >> 5]
    data, games = random_shard(rng, pool, games=600)
    seen: dict = {}
    first = [seen.setdefault(plain_key(r), i) for i, r in enumerate(split_records(data))]
    assert len(seen) < len(first) / 2  # duplicates are common here
    records = as_records(data)
    index = dedup.KeyIndex(rec.position_keys(records))
    assert index.first.tolist() == first
    assert index.kept.tolist() == [f == i for i, f in enumerate(first)]
    counts = dedup.duplicate_counts(records, np.array(games), index)
    assert counts["removed"] == len(first) - len(seen) == counts["records"] - counts["distinct"]
    assert sum(counts["removed_by_pieces"].values()) == counts["removed"]
