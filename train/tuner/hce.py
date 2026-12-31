"""The handcrafted evaluation in Python: as the engine rounds it, and as the linear form to be fitted.

The same rules as src/eval/hce/hce.cpp. tests/data/hce_fixture.txt holds scores that both must give,
and tuner.tune --check-parity compares the two on a whole record file.

`tables` is an array [phase][piece type][square] with phase 0 midgame, 1 endgame, types P N B R Q K
and squares seen from the piece's own side, a1 = 0.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from data.loader import Batch

PIECE_VALUES = np.array([100, 320, 330, 500, 900, 0])  # kPieceValues in src/eval/material.hpp
PHASE_WEIGHTS = np.array([0, 1, 1, 2, 4, 0])
MAX_PHASE = 24
ENTRIES = 6 * 64  # of one phase


class Features(NamedTuple):
    signs: np.ndarray  # float64 [position][entry]: own pieces minus enemy pieces reading the entry
    material: np.ndarray  # int64, centipawns from the side to move
    phase: np.ndarray  # int64, 0 to 24

    def evaluate(self, tables: np.ndarray) -> np.ndarray:
        """Centipawns from the side to move, before the engine's rounding: linear in the tables."""
        midgame, endgame = np.asarray(tables, dtype=np.float64).reshape(2, ENTRIES)
        tapered = (self.signs @ midgame) * self.phase + (self.signs @ endgame) * (
            MAX_PHASE - self.phase
        )
        return self.material + tapered / MAX_PHASE


class _Pieces(NamedTuple):
    position: np.ndarray
    kind: np.ndarray
    entry: np.ndarray  # type * 64 + square, seen from the piece's own side
    sign: np.ndarray  # 1 for the side to move, -1 for the other


def _pieces(batch: Batch) -> _Pieces:
    counts = np.diff(batch.offsets, append=len(batch.stm))
    enemy = batch.stm // ENTRIES
    # The loader gives every square as the side to move sees it. The tables are read from the
    # piece's own side, and the enemy sits on the other side of the board, so its squares have their
    # ranks mirrored: square ^ 56 flips the three rank bits and keeps the file. The type sits above
    # those bits and is not touched.
    entry = (batch.stm % ENTRIES) ^ (56 * enemy)
    return _Pieces(np.repeat(np.arange(len(counts)), counts), entry // 64, entry, 1 - 2 * enemy)


def _sum(pieces: _Pieces, values: np.ndarray, count: int) -> np.ndarray:
    # bincount adds in float64, which is exact for whole numbers of this size.
    return np.bincount(pieces.position, weights=values, minlength=count).astype(np.int64)


def _material_and_phase(pieces: _Pieces, count: int) -> tuple[np.ndarray, np.ndarray]:
    material = _sum(pieces, pieces.sign * PIECE_VALUES[pieces.kind], count)
    # Promotions can push the sum above the start position's 24. Without the cap the endgame weight
    # 24 - phase would turn negative.
    phase = np.minimum(_sum(pieces, PHASE_WEIGHTS[pieces.kind], count), MAX_PHASE)
    return material, phase


def features(batch: Batch) -> Features:
    count = len(batch.offsets)
    pieces = _pieces(batch)
    signs = np.bincount(
        pieces.position * ENTRIES + pieces.entry, weights=pieces.sign, minlength=count * ENTRIES
    ).reshape(count, ENTRIES)
    return Features(signs, *_material_and_phase(pieces, count))


def evaluate(batch: Batch, tables: np.ndarray) -> np.ndarray:
    """What evaluate_hce returns for each position with these tables, which must be integers."""
    midgame, endgame = tables.reshape(2, ENTRIES)
    count = len(batch.offsets)
    pieces = _pieces(batch)
    material, phase = _material_and_phase(pieces, count)
    total = _sum(pieces, pieces.sign * midgame[pieces.entry], count) * phase
    total += _sum(pieces, pieces.sign * endgame[pieces.entry], count) * (MAX_PHASE - phase)
    # C++ integer division truncates toward zero and Python's // rounds down. They differ on every
    # negative sum that is not a multiple of 24, so the division is done on the absolute value.
    return material + np.sign(total) * (np.abs(total) // MAX_PHASE)


def phases(batch: Batch) -> np.ndarray:
    return _material_and_phase(_pieces(batch), len(batch.offsets))[1]
