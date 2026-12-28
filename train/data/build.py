"""Builds the datasets of the shard comparison (D-034, D-036) from the generated shards.

  python -m data.build --out <new dir> [--write-common-manifest]
  python -m data.build --check-duplicates

Reads shard-0000.bin of shard-n5, shard-n10, shard-d3 and the held-out run, each checked against its
manifest in data-manifests/. In order: duplicates are removed within each input (INV-D5), the three
shards are split by game (INV-D4), and the held-out set is written twice, `full` and `common`. The
common subset leaves out every position that occurs in shard 0 of any of the three shards; the primary
loss and the score loss are computed on it, and the full-set loss on `full` (D-036). The subset is
fixed by data-manifests/heldout-common.txt, and a build whose subset differs from that file stops. --write-common-manifest writes the file once and never replaces
it.

The directory holds <shard>/{train,val,test} and heldout/{full,common}, each as .bin (records) and
.games.npy (full game index, first record, record count), with dataset.json and report.txt. It
appears only when complete, and an existing one is refused. data/loader.py reads it.

--check-duplicates writes nothing: it counts duplicates in every shard of each run, the overshoot
shard-0001.bin included, and compares the sums with the engine checker's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from data.dedup import KeyIndex, duplicate_counts
from data.loader import DATASET_FORMAT
from data.records import (
    RECORD,
    by_pieces,
    load_shard,
    parse_manifest,
    piece_counts,
    position_keys,
)
from data.split import PERCENT, SPLIT_SEED, SPLITS, games_table, split_of, whole_game_prefix

REPO = Path(__file__).resolve().parents[2]
SHARDS = ("shard-n5", "shard-n10", "shard-d3")
HELDOUT = "heldout"
COMMON_MANIFEST = REPO / "data-manifests" / "heldout-common.txt"

# duplicate_keys_within_shards as `engine datacheck` printed it for each run, summed over the run's
# shards. It uses the Zobrist key, so agreement checks the key of data/records.py on real data.
ENGINE_DUPLICATES = {
    "shard-n5": 431207,
    "shard-n10": 379501,
    "shard-d3": 246197,
    "heldout": 13691,
}


class Source(NamedTuple):
    name: str
    run: Path
    manifest: Path


class ShardKeys(NamedTuple):
    """What the overlap count needs from a shard after its records are written."""

    index: KeyIndex
    train: np.ndarray  # positions in the shard of the train records, increasing


def _write_set(
    out: Path, name: str, part: str, records: np.ndarray, games: np.ndarray, files: dict
) -> np.ndarray:
    """Writes one set and logs its two files. Returns the games table."""
    (out / name).mkdir(exist_ok=True)
    table = games_table(games)
    records.tofile(out / name / f"{part}.bin")
    np.save(out / name / f"{part}.games.npy", table)
    for file in (f"{name}/{part}.bin", f"{name}/{part}.games.npy"):
        with open(out / file, "rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        files[file] = {"sha256": digest, "records": len(records), "games": len(table)}
    return table


def _table_fits(table: np.ndarray, records: np.ndarray) -> bool:
    """Whether the table's rows cover the records one after another, each with at least one record,
    and name games whose low 16 bits are the ids stored in those records."""
    games, first, count = table.T
    ends = np.cumsum(count)
    if (count < 1).any() or count.sum() != len(records) or (first != ends - count).any():
        return False
    return np.array_equal(np.repeat(games % 65536, count), records["game_id"])


def check_splits(out: Path, name: str, distinct: int) -> None:
    """Reads a shard's written splits back and raises unless they hold `distinct` records, each
    games table fits its records, and no game (INV-D4) and no position is there twice. The tests
    cover small shards; this covers the real one.

    A record stores the low 16 bits of its game index, so that is what the table can be compared
    with. The games table alone would not show a game that was written under another index.
    """
    parts = {p: np.fromfile(out / name / f"{p}.bin", dtype=RECORD) for p in SPLITS}
    tables = {p: np.load(out / name / f"{p}.games.npy") for p in SPLITS}
    for p in SPLITS:
        if not _table_fits(tables[p], parts[p]):
            raise ValueError(f"{name}: {p}.games.npy does not match the records of {p}.bin")
    records = np.concatenate([parts[p] for p in SPLITS])
    if len(records) != distinct:
        raise ValueError(f"{name}: the splits hold {len(records)} records, expected {distinct}")
    games = np.concatenate([tables[p][:, 0] for p in SPLITS])
    if len(np.unique(games)) != len(games):
        raise ValueError(f"{name}: a game is in more than one split")
    repeated = int((~KeyIndex(position_keys(records)).kept).sum())
    if repeated:
        raise ValueError(f"{name}: {repeated} positions are in the splits twice")


def _overlap(found: np.ndarray, pieces: np.ndarray) -> dict:
    return {
        "records": int(found.sum()),
        "fraction": f"{found.mean():.6f}",
        "by_pieces": by_pieces(pieces[found]),
    }


def _common_manifest_text(info: dict) -> str:
    lines = ["heldout-common 1"]
    for part in ("common", "full"):
        entry = info["files"][f"{HELDOUT}/{part}.bin"]
        lines.append(
            f"{part}.bin sha256 {entry['sha256']} records {entry['records']} games {entry['games']}"
        )
    for name, entry in info["inputs"].items():
        lines.append(
            f"input {name} {entry['file']} sha256 {entry['sha256']}"
            f" records {entry['dedup']['records']}"
        )
    return "\n".join(lines) + "\n"


def report_lines(value, prefix: str = "") -> Iterator[str]:
    """dataset.json as one "dotted.name value" line per entry."""
    for key, item in value.items():
        if isinstance(item, dict):
            yield from report_lines(item, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key} {item}"


def _build_into(out: Path, shards: list[Source], heldout: Source) -> dict:
    inputs: dict = {}
    files: dict = {}
    keys: dict[str, ShardKeys] = {}
    train_tables: dict[str, np.ndarray] = {}

    for source in shards:
        shard = load_shard(*source)
        index = KeyIndex(position_keys(shard.records))
        inputs[source.name] = {
            "file": shard.entry.file,
            "sha256": shard.entry.sha256,
            "dedup": duplicate_counts(shard.records, shard.games, index),
        }
        # Dedup comes before the split. The other order would leave a position that two games share
        # in both train and validation.
        parts = split_of(shard.games)
        for number, part in enumerate(SPLITS):
            chosen = np.flatnonzero(index.kept & (parts == number))
            table = _write_set(
                out, source.name, part, shard.records[chosen], shard.games[chosen], files
            )
            if part == "train":
                keys[source.name] = ShardKeys(index, chosen)
                train_tables[source.name] = table
        check_splits(out, source.name, inputs[source.name]["dedup"]["distinct"])

    target = min(int(table[:, 2].sum()) for table in train_tables.values())
    equal_size: dict = {"target": target}
    for name, table in train_tables.items():
        games, records = whole_game_prefix(table, target)
        equal_size[name] = {"records": records, "games": games}

    held = load_shard(*heldout)
    held_index = KeyIndex(position_keys(held.records))
    inputs[heldout.name] = {
        "file": held.entry.file,
        "sha256": held.entry.sha256,
        "dedup": duplicate_counts(held.records, held.games, held_index),
    }
    records, games = held.records[held_index.kept], held.games[held_index.kept]
    held_keys, pieces = position_keys(records), piece_counts(records)
    overlap: dict = {}
    union = np.zeros(len(records), dtype=bool)
    for name, (index, train) in keys.items():
        # A position found in the shard is reported by its first record, the one dedup kept, so its
        # split is that of the only copy left.
        at = index.lookup(held_keys)
        in_shard = at >= 0
        in_train = in_shard & np.isin(at, train)
        in_equal = in_shard & np.isin(at, train[: equal_size[name]["records"]])
        overlap[name] = {
            "shard": _overlap(in_shard, pieces),
            "train": _overlap(in_train, pieces),
            "equal_train": _overlap(in_equal, pieces),
        }
        union |= in_shard
    overlap["union"] = _overlap(union, pieces)
    _write_set(out, HELDOUT, "full", records, games, files)
    _write_set(out, HELDOUT, "common", records[~union], games[~union], files)

    return {
        "format": DATASET_FORMAT,
        "split": {"seed": SPLIT_SEED, "percent": dict(zip(SPLITS, PERCENT))},
        "inputs": inputs,
        "equal_size": equal_size,
        "overlap": overlap,
        "files": files,
    }


def build(
    shards: list[Source], heldout: Source, out: Path, common_manifest: Path, write_common: bool
) -> dict:
    """Writes the dataset directory and returns the contents of its dataset.json."""
    if out.exists():
        raise ValueError(f"{out} exists; a dataset is never overwritten")
    if write_common and common_manifest.exists():
        raise ValueError(f"{common_manifest} exists and is never replaced")
    if not write_common and not common_manifest.exists():
        raise ValueError(f"{common_manifest} does not exist; see --write-common-manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{out.name}.", suffix=".tmp", dir=out.parent))
    try:
        info = _build_into(work, shards, heldout)
        (work / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
        (work / "report.txt").write_text("".join(f"{line}\n" for line in report_lines(info)))
        text = _common_manifest_text(info)
        if write_common:
            with open(common_manifest, "x") as handle:
                handle.write(text)
        elif common_manifest.read_text() != text:
            raise ValueError(f"the common held-out subset differs from {common_manifest}:\n{text}")
        work.rename(out)
    except BaseException:
        shutil.rmtree(work)
        raise
    return info


def count_duplicates(source: Source) -> list[int]:
    """Duplicates within each shard the manifest names. The only reader of shard-0001.bin."""
    counts = []
    for number in range(len(parse_manifest(source.manifest.read_text()))):
        shard = load_shard(*source, number=number)
        index = KeyIndex(position_keys(shard.records))
        counts.append(duplicate_counts(shard.records, shard.games, index)["removed"])
    return counts


def check_duplicates(sources: list[Source], engine: dict[str, int]) -> tuple[list[str], bool]:
    lines, passed = [], True
    for source in sources:
        counts = count_duplicates(source)
        equal = sum(counts) == engine[source.name]
        passed = passed and equal
        lines.append(
            f"{source.name} {' + '.join(map(str, counts))} = {sum(counts)},"
            f" engine {engine[source.name]}: {'equal' if equal else 'DIFFERENT'}"
        )
    return lines, passed


def main() -> int:
    parser = argparse.ArgumentParser(prog="data.build")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check-duplicates", action="store_true")
    parser.add_argument("--write-common-manifest", action="store_true")
    args = parser.parse_args()
    if args.check_duplicates and args.write_common_manifest:
        parser.error("--write-common-manifest needs --out")
    sources = [
        Source(name, REPO / "data" / "runs" / name, REPO / "data-manifests" / f"{name}.txt")
        for name in (*SHARDS, HELDOUT)
    ]
    try:
        if args.check_duplicates:
            lines, passed = check_duplicates(sources, ENGINE_DUPLICATES)
            print("\n".join(lines))
            return 0 if passed else 1
        info = build(
            sources[:-1], sources[-1], args.out, COMMON_MANIFEST, args.write_common_manifest
        )
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"refused: {error}")
    print("\n".join(report_lines(info)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
