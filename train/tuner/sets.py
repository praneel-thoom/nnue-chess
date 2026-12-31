"""The data the tuner may read: one shard of a dataset that data.build wrote.

train fits, val chooses the prior width, and test is the overfitting check. test opens once, and
only when the weights file is on disk, so nothing it shows can change the tables. The held-out set
of the shard comparison (D-034, D-036) is kept for comparing networks and is always refused.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from data.build import SHARDS
from data.loader import Dataset


class Sets:
    def __init__(self, directory: Path, shard: str):
        # A list of allowed names, not a list of refused ones, so no spelling of a path gets through.
        if shard not in SHARDS:
            raise ValueError(f"{shard!r} is not a shard; the tuner reads {', '.join(SHARDS)}")
        self.directory, self.shard = Path(directory), shard
        self._files = json.loads((self.directory / "dataset.json").read_text())["files"]
        self._test_opened = False

    def path(self, part: str) -> Path:
        return self.directory / self.shard / f"{part}.bin"

    def _entry(self, part: str) -> dict:
        return self._files[f"{self.shard}/{part}.bin"]

    def sha256(self, part: str) -> str:
        """As dataset.json has it. Opening the part checks the file against it."""
        return self._entry(part)["sha256"]

    def games(self, part: str) -> int:
        return self._entry(part)["games"]

    def open(self, part: str) -> Dataset:
        if part == "train":
            # Every record: the equal-size cut is for comparing shards with each other.
            return Dataset(self.directory, self.shard, "train", equal_size=False)
        if part == "val":
            return Dataset(self.directory, self.shard, "val")
        if part == "test":
            raise ValueError("the test part is read once, by a run whose tables are final")
        raise ValueError(f"{part!r} is not a part the tuner reads")

    def open_test(self, weights: Path) -> tuple[Dataset, np.ndarray]:
        """The test part and the number of records of each of its games. `weights` is the file with
        the final tables, which must exist."""
        if not weights.is_file():
            raise ValueError(f"no {weights}: the test part opens after the tables are final")
        if self._test_opened:
            raise ValueError("the test part was already read")
        self._test_opened = True
        return Dataset(self.directory, self.shard, "test"), self._game_lengths("test")

    def _game_lengths(self, part: str) -> np.ndarray:
        file = f"{self.shard}/{part}.games.npy"
        with open(self.directory / file, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != self._files[file]["sha256"]:
            raise ValueError(f"{file}: SHA-256 {digest} differs from dataset.json")
        # Rows (full game index, first record, record count), in the order of the records.
        return np.load(self.directory / file)[:, 2]
