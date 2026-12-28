"""Shards as numpy arrays: reading against the manifest, validation, game index and position key.

The layout is that of src/datagen/format.hpp; data/format.py is the one-record-at-a-time version of
the same decoder, and the tests check this module against it.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from data import format as fmt

RECORD = np.dtype(
    [
        ("occupancy", "<u8"),
        ("pieces", "u1", (16,)),
        ("state", "<u2"),
        ("score", "<i2"),
        ("result", "u1"),
        ("fullmove", "u1"),
        ("game_id", "<u2"),
    ]
)
assert RECORD.itemsize == fmt.RECORD_BYTES

# Side to move, castling and en passant file: bits 0 to 8 of the state. The rest is the halfmove
# clock, which the engine's key() leaves out as well.
POSITION_STATE_MASK = (1 << fmt.HALFMOVE_SHIFT) - 1
KEY_BYTES = 26

# Lowest and highest piece count of each group in the reports.
PIECE_GROUPS = ((2, 4), (5, 7), (8, 15), (16, 23), (24, 32))

_MANIFEST_LINE = re.compile(
    r"(shard-\d{4}\.bin) sha256 ([0-9a-f]{64}) records (\d+) games (\d+) first (\d+) last (\d+)"
)


class ManifestLine(NamedTuple):
    file: str
    sha256: str
    records: int
    games: int
    first: int
    last: int


class Shard(NamedTuple):
    name: str
    entry: ManifestLine
    records: np.ndarray  # RECORD, in file order
    games: np.ndarray  # int64, the full game index of each record


def parse_manifest(text: str) -> list[ManifestLine]:
    lines = []
    for raw in text.splitlines():
        match = _MANIFEST_LINE.fullmatch(raw)
        if match is None:
            raise ValueError(f"not a manifest line: {raw!r}")
        lines.append(ManifestLine(match[1], match[2], *(int(v) for v in match.groups()[2:])))
    return lines


def piece_counts(records: np.ndarray) -> np.ndarray:
    return np.bitwise_count(records["occupancy"])


def by_pieces(counts: np.ndarray) -> dict[str, int]:
    return {
        f"{low}-{high}": int(((counts >= low) & (counts <= high)).sum())
        for low, high in PIECE_GROUPS
    }


def piece_codes(records: np.ndarray) -> np.ndarray:
    """The 32 nibbles of each record in piece order, low nibble first."""
    packed = records["pieces"]
    codes = np.empty((len(records), fmt.MAX_PIECES), dtype=np.uint8)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    return codes


def _malformed(records: np.ndarray) -> np.ndarray:
    """True for each record that data.format.decode refuses."""
    count = piece_counts(records)
    codes = piece_codes(records)
    used = np.arange(fmt.MAX_PIECES) < count[:, None]
    bad = count > fmt.MAX_PIECES
    bad |= np.where(used, codes > 11, codes != 0).any(axis=1)
    bad |= ((records["state"] >> fmt.EP_SHIFT) & 0xF) > 8
    bad |= records["result"] > 2
    bad |= records["fullmove"] == 0
    return bad


def check_records(records: np.ndarray, chunk: int = 1 << 20) -> None:
    """Raises if any record is malformed. In chunks, because the unpacked nibbles take as much
    memory as the records."""
    count, first = 0, None
    for start in range(0, len(records), chunk):
        found = np.flatnonzero(_malformed(records[start : start + chunk]))
        count += len(found)
        if first is None and len(found):
            first = start + int(found[0])
    if count:
        raise ValueError(f"{count} malformed records, the first at index {first}")


def full_game_index(ids: np.ndarray, first_game: int) -> np.ndarray:
    """The full game index of each record from the stored low 16 bits.

    Games are stored in increasing index order, so the difference of two neighbouring ids, taken
    modulo 2^16, is the step in the index. A gap of 65,536 games or more would be lost here; the
    caller compares the last game with the manifest, which such a gap would change.
    """
    if ids[0] != first_game % 65536:
        raise ValueError(f"id {ids[0]} does not fit the manifest's first game {first_game}")
    # uint16 subtraction wraps modulo 2^16, which is the step wanted.
    steps = np.diff(ids.astype(np.uint16)).astype(np.int64)
    return first_game + np.concatenate([[0], np.cumsum(steps)])


def position_keys(records: np.ndarray) -> np.ndarray:
    """One 26-byte key per record: pieces on squares, side to move, castling and en passant.

    The same information as the engine's Zobrist key, without collisions: datagen stores an en
    passant file only when a legal capture exists, the rule the engine's key follows too (D-013).
    The dtype is void, not bytes ("S"), because numpy ignores trailing zero bytes of the latter.
    """
    data = records.view(np.uint8).reshape(len(records), fmt.RECORD_BYTES)
    keys = data[:, :KEY_BYTES].copy()
    keys[:, 25] &= POSITION_STATE_MASK >> 8
    return keys.view(f"V{KEY_BYTES}").ravel()


def load_shard(name: str, run: Path, manifest: Path, number: int = 0) -> Shard:
    """Reads one shard of a run and checks it against its manifest line. Raises ValueError if the
    bytes, the counts or the game indices differ, or if a record is malformed."""
    file = f"shard-{number:04d}.bin"
    entries = [line for line in parse_manifest(manifest.read_text()) if line.file == file]
    if len(entries) != 1:
        raise ValueError(f"{manifest.name}: {len(entries)} lines for {file}, expected 1")
    entry = entries[0]
    where = f"{name}/{file}"
    data = (run / file).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry.sha256:
        raise ValueError(f"{where}: SHA-256 {digest}, the manifest has {entry.sha256}")
    if len(data) != entry.records * fmt.RECORD_BYTES or entry.records == 0:
        raise ValueError(f"{where}: {len(data)} bytes, the manifest has {entry.records} records")
    records = np.frombuffer(data, dtype=RECORD)
    try:
        check_records(records)
        games = full_game_index(records["game_id"], entry.first)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
    if games[-1] != entry.last:
        raise ValueError(f"{where}: last game {games[-1]}, the manifest has {entry.last}")
    count = 1 + int(np.count_nonzero(np.diff(games)))
    if count != entry.games:
        raise ValueError(f"{where}: {count} games, the manifest has {entry.games}")
    return Shard(name, entry, records, games)
