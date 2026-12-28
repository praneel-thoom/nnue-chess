"""Records for the data preparation tests: a tiny shard written out by hand, and random shards.

The hand-made shard has known duplicates and known game boundaries. Its expected counts are written
as literals here and in the tests, never computed by the code under test.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from data import format as fmt

A = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3"
B = "4k3/8/8/8/8/8/8/R3K3 w - - 10 40"
B_OTHER_CLOCKS = "4k3/8/8/8/8/8/8/R3K3 w - - 24 71"
C = "4k3/8/8/8/8/8/8/3QK3 b - - 0 50"
D = "4k3/pp6/8/8/8/8/PP6/4K3 w - - 0 30"
E = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 60"
E_BLACK = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 60"
F = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 20"
F_LESS_CASTLING = "r3k2r/8/8/8/8/8/8/R3K2R w KQk - 0 20"
G = "4k3/8/8/3pP3/8/8/8/4K3 w - - 0 35"
G_EN_PASSANT = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 35"

# (full game index, FEN, score, result). Game 65546 = 10 + 65536 stores the same 16 bits as game 10.
TINY = [
    (10, A, 11, 2),
    (10, B, 500, 2),
    (10, C, 900, 2),
    (40010, B_OTHER_CLOCKS, 480, 1),
    (40010, D, 0, 1),
    (65546, E, 100, 0),
    (65546, F, 20, 0),
    (65547, A, 11, 2),
    (65547, C, 900, 2),
    (65550, D, 0, 1),
    (65550, E_BLACK, 90, 1),
    (65550, F_LESS_CASTLING, 21, 1),
    (65550, G, 5, 1),
    (65550, G_EN_PASSANT, 6, 1),
]
TINY_KEPT = [0, 1, 2, 4, 5, 6, 10, 11, 12, 13]
# Removed record -> the earlier record with the same position.
TINY_FIRST = {3: 1, 7: 0, 8: 2, 9: 4}


def encode_rows(rows) -> bytes:
    return b"".join(
        fmt.encode(fen, score, result, game % 65536) for game, fen, score, result in rows
    )


def write_run(root: Path, name: str, shards: list[tuple[bytes, list[int]]]) -> tuple[Path, Path]:
    """Writes a run directory and its manifest from (bytes, full game index per record) per shard."""
    run = root / "runs" / name
    run.mkdir(parents=True)
    lines = []
    for number, (data, games) in enumerate(shards):
        file = f"shard-{number:04d}.bin"
        (run / file).write_bytes(data)
        lines.append(
            f"{file} sha256 {hashlib.sha256(data).hexdigest()} records {len(games)}"
            f" games {len(set(games))} first {games[0]} last {games[-1]}\n"
        )
    manifest = root / "manifests" / f"{name}.txt"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text("".join(lines))
    return run, manifest


def rows_run(root: Path, name: str, rows) -> tuple[Path, Path]:
    return write_run(root, name, [(encode_rows(rows), [row[0] for row in rows])])


def random_position(rng: np.random.Generator) -> tuple[int, bytes, int]:
    """Occupancy, packed pieces and the nine state bits of the position. Well formed as a record,
    not a legal chess position."""
    count = int(rng.integers(2, 33))
    occupancy = sum(1 << int(s) for s in rng.choice(64, size=count, replace=False))
    codes = [int(c) for c in rng.integers(0, 12, size=count)] + [0] * (32 - count)
    pieces = bytes(codes[2 * i] | codes[2 * i + 1] << 4 for i in range(16))
    state = int(rng.integers(0, 32)) | int(rng.integers(0, 9)) << 5
    return occupancy, pieces, state


def random_shard(
    rng: np.random.Generator, pool, games: int, first_game: int = 0
) -> tuple[bytes, list[int]]:
    """Games of 1 to 12 records with positions drawn from `pool`, so that positions repeat across
    games but never within one. Labels, clocks and the gaps between game indices are random."""
    out, index, game = [], [], first_game
    for _ in range(games):
        result = int(rng.integers(0, 3))
        for p in rng.choice(len(pool), size=int(rng.integers(1, 13)), replace=False):
            occupancy, pieces, state = pool[p]
            tail = (
                state | int(rng.integers(0, 100)) << 9,
                int(rng.integers(-2000, 2001)),
                result,
                int(rng.integers(1, 255)),
                game % 65536,
            )
            out.append(occupancy.to_bytes(8, "little") + pieces + fmt._TAIL.pack(*tail))
            index.append(game)
        game += int(rng.integers(1, 4))
    return b"".join(out), index


def plain_key(record: bytes) -> tuple[bytes, int]:
    """The position of a record, read without the code under test."""
    return record[:24], int.from_bytes(record[24:26], "little") & 0x1FF


def split_records(data: bytes) -> list[bytes]:
    return [data[i : i + 32] for i in range(0, len(data), 32)]
