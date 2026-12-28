"""Removal of duplicate positions within one shard (INV-D5, D-036).

The first record of a position in file order stays, with its own score and result; later ones go.
"""

from __future__ import annotations

import numpy as np

from data.records import by_pieces, piece_counts


class KeyIndex:
    """The distinct positions of a shard and where each occurs first.

    first[i] is the index of the first record with the key of record i, so kept[i] is true exactly
    when record i is that first record.
    """

    def __init__(self, keys: np.ndarray):
        # A stable sort leaves equal keys in file order, so each group starts with its first record.
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        starts = np.flatnonzero(np.concatenate([[True], ordered[1:] != ordered[:-1]]))
        self._distinct = ordered[starts]
        self._first_of_distinct = order[starts]
        self.multiplicity = np.diff(starts, append=len(keys))
        self.first = np.empty(len(keys), dtype=np.int64)
        self.first[order] = np.repeat(self._first_of_distinct, self.multiplicity)
        self.kept = self.first == np.arange(len(keys))

    def lookup(self, keys: np.ndarray) -> np.ndarray:
        """The index of the first record with each key, or -1 where the shard does not hold it."""
        at = np.searchsorted(self._distinct, keys)
        at[at == len(self._distinct)] = 0
        return np.where(self._distinct[at] == keys, self._first_of_distinct[at], -1)


def duplicate_counts(records: np.ndarray, games: np.ndarray, index: KeyIndex) -> dict:
    """What dedup removes, for the log. Raises if a game holds a position twice: datagen drops
    positions that occurred before in the game, so that would mean a wrong key or game index."""
    removed = np.flatnonzero(~index.kept)
    first = index.first[removed]
    same_game = int((games[removed] == games[first]).sum())
    if same_game:
        raise ValueError(f"{same_game} duplicate positions within one game")
    all_games = len(np.unique(games))
    return {
        "records": len(records),
        "distinct": len(records) - len(removed),
        "removed": len(removed),
        "removed_fraction": f"{len(removed) / len(records):.6f}",
        "repeated_keys": int((index.multiplicity > 1).sum()),
        "largest_multiplicity": int(index.multiplicity.max()),
        "removed_result_differs": int(
            (records["result"][removed] != records["result"][first]).sum()
        ),
        "removed_score_differs": int((records["score"][removed] != records["score"][first]).sum()),
        "games": all_games,
        "games_left_empty": all_games - len(np.unique(games[index.kept])),
        "removed_by_pieces": by_pieces(piece_counts(records[removed])),
    }
