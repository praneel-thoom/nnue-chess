"""Positions, results and a dataset directory for the tuner tests. All synthetic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from data import format as fmt
from data.records import RECORD

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "src" / "eval" / "hce" / "pst_tables.hpp"
FIXTURE = REPO / "tests" / "data" / "hce_fixture.txt"

VALUES = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}
PHASE = {"P": 0, "N": 1, "B": 1, "R": 2, "Q": 4, "K": 0}
WHITE_KING, BLACK_KING = 5, 11


def fixture() -> tuple[list[str], list[int]]:
    lines = [line.split(";") for line in FIXTURE.read_text().splitlines()]
    return [fen for fen, _ in lines], [int(score) for _, score in lines]


def as_records(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=RECORD)


def records_of(fens, results=None) -> np.ndarray:
    results = [1] * len(fens) if results is None else results
    return as_records(b"".join(fmt.encode(f, 0, r, 0) for f, r in zip(fens, results)))


def slow_evaluation(fen: str, tables) -> tuple[int, float]:
    """The evaluation from the side to move, one piece at a time from the FEN: as the engine rounds
    it, and before the rounding. `tables[phase][type][square]` as in pst_tables.hpp."""
    board, stm = fen.split()[:2]
    material = midgame = endgame = phase = 0
    for row, text in enumerate(board.split("/")):
        file = 0
        for ch in text:
            if ch.isdigit():
                file += int(ch)
                continue
            kind = "PNBRQK".index(ch.upper())
            # The first FEN row is rank 8: the far rank for White, the back rank for Black.
            entry = 8 * (7 - row if ch.isupper() else row) + file
            sign = 1 if ch.isupper() == (stm == "w") else -1
            material += sign * VALUES[ch.upper()]
            midgame += sign * int(tables[0][kind][entry])
            endgame += sign * int(tables[1][kind][entry])
            phase += PHASE[ch.upper()]
            file += 1
    phase = min(phase, 24)
    total = midgame * phase + endgame * (24 - phase)
    rounded = total // 24 if total >= 0 else -(-total // 24)
    return material + rounded, material + total / 24


def random_records(rng: np.random.Generator, count: int) -> np.ndarray:
    """Positions with one king a side and 2 to 14 other pieces on any squares, pawns on the first and
    last rank included. Well formed as records, not legal chess. All results are draws."""
    out = np.zeros(count, dtype=RECORD)
    for i in range(count):
        pieces = int(rng.integers(4, 17))
        squares = np.sort(rng.choice(64, size=pieces, replace=False))
        others = rng.choice([0, 1, 2, 3, 4, 6, 7, 8, 9, 10], size=pieces - 2)
        codes = rng.permutation([WHITE_KING, BLACK_KING, *others])
        out[i]["occupancy"] = sum(1 << int(s) for s in squares)
        padded = np.concatenate([codes, np.zeros(32 - pieces, dtype=np.int64)])
        out[i]["pieces"] = padded[0::2] | padded[1::2] << 4
        out[i]["state"] = int(rng.integers(0, 2))
    out["result"], out["fullmove"] = 1, 30
    return out


def play(rng: np.random.Generator, records: np.ndarray, win: np.ndarray) -> np.ndarray:
    """The records with a win or a loss drawn for each, never a draw. `win` is the chance of the side
    to move. Stored from White's side, as the format has it, so a reader must turn it back."""
    out = records.copy()
    mover_wins = rng.random(len(out)) < win
    black = (out["state"] & 1).astype(bool)
    out["result"] = np.where(mover_wins != black, 2, 0)
    return out


def game_lengths(records: int) -> np.ndarray:
    """Games of 1, 2, ... 19 records and again from 1, the last one cut to fit."""
    ends = np.cumsum(np.arange(records) % 19 + 1)
    ends = np.append(ends[ends < records], records)
    return np.diff(ends, prepend=0)


def write_dataset(root: Path, parts: dict[str, np.ndarray]) -> Path:
    """A dataset directory with one shard, shard-n10, and a held-out set holding rubbish. The games
    have the lengths of game_lengths()."""
    files = {}
    (root / "shard-n10").mkdir(parents=True)
    (root / "heldout").mkdir()
    for part, records in parts.items():
        lengths = game_lengths(len(records))
        table = np.stack([np.arange(len(lengths)), np.cumsum(lengths) - lengths, lengths], axis=1)
        records = records.copy()
        records["game_id"] = np.repeat(table[:, 0], lengths)
        records.tofile(root / "shard-n10" / f"{part}.bin")
        np.save(root / "shard-n10" / f"{part}.games.npy", table)
        for file in (f"shard-n10/{part}.bin", f"shard-n10/{part}.games.npy"):
            digest = hashlib.sha256((root / file).read_bytes()).hexdigest()
            files[file] = {"sha256": digest, "records": len(records), "games": len(table)}
    for part in ("full", "common"):
        (root / "heldout" / f"{part}.bin").write_bytes(b"not to be read")
        files[f"heldout/{part}.bin"] = {"sha256": "0" * 64, "records": 0, "games": 0}
    info = {"format": "dataset 1", "files": files, "equal_size": {}}
    (root / "dataset.json").write_text(json.dumps(info))
    return root
