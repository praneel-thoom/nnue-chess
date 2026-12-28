"""Training batches from a dataset that data.build wrote.

Records store score and result from White's side; this module is where they are converted to the
side to move (INV-D2). Arrays are numpy; torch.from_numpy wraps them without a copy.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from data import format as fmt
from data.records import RECORD, piece_codes, piece_counts

DATASET_FORMAT = "dataset 1"


class Batch(NamedTuple):
    """`stm` and `nstm` hold the active feature indices of all positions one after another, as
    EmbeddingBag takes them; position i starts at offsets[i] in both."""

    stm: np.ndarray  # int32, from the side to move
    nstm: np.ndarray  # int32, from the other side
    offsets: np.ndarray  # int32
    score: np.ndarray  # float32, centipawns from the side to move
    result: np.ndarray  # float32, 0, 0.5 or 1 from the side to move


def make_batch(records: np.ndarray) -> Batch:
    """Feature indices as spec Section 3 defines them: rel * 384 + type * 64 + square, with rel 0
    for the viewer's own pieces and the ranks mirrored (square ^ 56) for Black."""
    count = piece_counts(records).astype(np.int32)
    # Byte k of the little-endian occupancy holds squares 8k to 8k + 7, lowest bit first, so the
    # unpacked columns are the squares 0 to 63.
    occupancy = records["occupancy"].copy().view(np.uint8).reshape(-1, 8)
    row, square = np.nonzero(np.unpackbits(occupancy, axis=1, bitorder="little"))
    # nonzero walks each row in increasing square order, the order in which the nibbles are stored,
    # so the used nibbles of all rows line up with it.
    used = np.arange(fmt.MAX_PIECES) < count[:, None]
    code = piece_codes(records)[used].astype(np.int32)
    colour, kind = code // 6, code % 6
    square = square.astype(np.int32)

    white_view = colour * 384 + kind * 64 + square
    black_view = (1 - colour) * 384 + kind * 64 + (square ^ 56)
    black = (records["state"] & 1).astype(bool)
    black_moves = black[row]
    score = records["score"].astype(np.float32)
    result = records["result"].astype(np.float32) / 2
    return Batch(
        stm=np.where(black_moves, black_view, white_view),
        nstm=np.where(black_moves, white_view, black_view),
        offsets=np.cumsum(count, dtype=np.int32) - count,
        score=np.where(black, -score, score),
        result=np.where(black, 1 - result, result),
    )


class Dataset:
    """One set of a dataset directory, for example Dataset(dir, "shard-n5", "train").

    The held-out sets are Dataset(dir, "heldout", "common"), for the primary loss and the score
    loss, and Dataset(dir, "heldout", "full"), for the full-set loss (D-036). A train set needs `equal_size` stated: True cuts it to the whole-game prefix that makes the three shards
    the same size, False reads all of it, so that no comparison trains on unequal sizes by omission.
    """

    def __init__(self, directory: Path, name: str, part: str, equal_size: bool | None = None):
        directory = Path(directory)
        info = json.loads((directory / "dataset.json").read_text())
        if info.get("format") != DATASET_FORMAT:
            raise ValueError(f"dataset.json: format {info.get('format')!r}, not {DATASET_FORMAT!r}")
        file = f"{name}/{part}.bin"
        if file not in info["files"]:
            raise ValueError(f"no set {file} in {directory}")
        # Before the hash, which reads the whole file.
        if part == "train" and equal_size is None:
            raise ValueError(f"{file}: state equal_size=True or equal_size=False")
        if equal_size and part != "train":
            raise ValueError(f"equal size applies to train sets, not to {file}")
        with open(directory / file, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != info["files"][file]["sha256"]:
            raise ValueError(f"{file}: SHA-256 {digest} differs from dataset.json")
        self.records = np.memmap(directory / file, dtype=RECORD, mode="r")
        if equal_size:
            self.records = self.records[: info["equal_size"][name]["records"]]

    def __len__(self) -> int:
        return len(self.records)

    def batches(self, batch_size: int, seed: int | None = None, epoch: int = 0) -> Iterator[Batch]:
        """Every record once, the last batch possibly shorter. In file order without a seed,
        otherwise in an order that depends on (seed, epoch) alone."""
        if batch_size < 1:
            raise ValueError(f"batch size {batch_size}, expected at least 1")
        order = None
        if seed is not None:
            order = np.random.default_rng([seed, epoch]).permutation(len(self))
        for start in range(0, len(self), batch_size):
            part = slice(start, start + batch_size)
            yield make_batch(np.asarray(self.records[part if order is None else order[part]]))
