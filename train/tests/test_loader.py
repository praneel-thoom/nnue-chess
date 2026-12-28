"""The loader: feature indices of spec Section 3 and the conversion to the side to move (INV-D2)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from data_samples import random_position, random_shard, split_records

from data import format as fmt
from data import loader
from data import records as rec

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "data" / "format_fixture.bin"


def as_records(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=rec.RECORD)


def slow_features(fen: str, white_view: bool) -> list[int]:
    """Spec Section 3, one piece at a time from the FEN."""
    out = []
    for row, text in enumerate(fen.split()[0].split("/")):
        file = 0
        for ch in text:
            if ch.isdigit():
                file += int(ch)
                continue
            square = (7 - row) * 8 + file
            rel = 0 if ch.isupper() == white_view else 1
            seen = square if white_view else square ^ 56
            out.append(rel * 384 + "PNBRQK".index(ch.upper()) * 64 + seen)
            file += 1
    return sorted(out)


def rows(batch: loader.Batch, name: str) -> list[list[int]]:
    parts = np.split(getattr(batch, name), batch.offsets[1:])
    return [sorted(part.tolist()) for part in parts]


def test_hand_computed_indices_and_labels():
    # White king e1 (4), white pawn e2 (12), black king g8 (62), black rook a8 (56).
    board = "r5k1/8/8/8/8/8/4P3/4K3"
    data = fmt.encode(f"{board} w - - 0 9", 150, 2, 0) + fmt.encode(f"{board} b - - 0 9", 150, 2, 0)
    batch = loader.make_batch(as_records(data))
    # Types P N B R Q K = 0..5: a pawn starts at 0, a rook at 192, a king at 320.
    white = [12, 320 + 4, 384 + 192 + 56, 384 + 320 + 62]
    # Seen by Black the ranks are mirrored: a8 is 0, g8 is 6, e2 is 52, e1 is 60.
    black = [192 + 0, 320 + 6, 384 + 52, 384 + 320 + 60]
    assert rows(batch, "stm") == [white, black]
    assert rows(batch, "nstm") == [black, white]
    assert batch.offsets.tolist() == [0, 4]
    assert batch.score.tolist() == [150.0, -150.0]
    assert batch.result.tolist() == [1.0, 0.0]
    assert [a.dtype for a in batch] == [np.int32] * 3 + [np.float32] * 2


def test_agrees_with_a_slow_reference():
    rng = np.random.default_rng(11)
    pool = [random_position(rng) for _ in range(400)]
    data = FIXTURE.read_bytes() + random_shard(rng, pool, games=100)[0]
    batch = loader.make_batch(as_records(data))
    # random_position may set an en passant file; the FEN then has a square, which is ignored here.
    decoded = [fmt.decode(r) for r in split_records(data)]
    white = [d.fen.split()[1] == "w" for d in decoded]
    assert rows(batch, "stm") == [slow_features(d.fen, w) for d, w in zip(decoded, white)]
    assert rows(batch, "nstm") == [slow_features(d.fen, not w) for d, w in zip(decoded, white)]
    assert batch.score.tolist() == [d.score if w else -d.score for d, w in zip(decoded, white)]
    results = [(d.result if w else 2 - d.result) / 2 for d, w in zip(decoded, white)]
    assert batch.result.tolist() == results
    assert set(white) == {True, False}


def test_colour_flip_gives_the_same_input():
    def flip(fen: str) -> str:
        board, stm, _, _, half, full = fen.split()
        board = "/".join(reversed(board.split("/"))).swapcase()
        return f"{board} {'b' if stm == 'w' else 'w'} - - {half} {full}"

    decoded = [fmt.decode(r) for r in split_records(FIXTURE.read_bytes())]
    flipped = b"".join(fmt.encode(flip(d.fen), 0, 2 - d.result, 0) for d in decoded)
    one = loader.make_batch(as_records(FIXTURE.read_bytes()))
    two = loader.make_batch(as_records(flipped))
    assert rows(one, "stm") == rows(two, "stm")
    assert rows(one, "nstm") == rows(two, "nstm")
    assert one.result.tolist() == two.result.tolist()


@pytest.fixture
def numbered_set(tmp_path):
    """A dataset of 100 records whose score is their position in the file, equal size 70."""
    board = "4k3/8/8/8/8/8/8/4K3 w - - 0 9"
    data = b"".join(fmt.encode(board, i, 1, i // 10) for i in range(100))
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "train.bin").write_bytes(data)
    entry = {"sha256": hashlib.sha256(data).hexdigest(), "records": 100}
    info = {
        "format": "dataset 1",
        "files": {"s/train.bin": entry},
        "equal_size": {"s": {"records": 70}},
    }
    (tmp_path / "dataset.json").write_text(json.dumps(info))
    return tmp_path


def scores(dataset, **kwargs) -> list[int]:
    return [int(s) for batch in dataset.batches(32, **kwargs) for s in batch.score]


def test_file_order_and_equal_size(numbered_set):
    assert scores(loader.Dataset(numbered_set, "s", "train", equal_size=False)) == list(range(100))
    equal = loader.Dataset(numbered_set, "s", "train", equal_size=True)
    assert len(equal) == 70
    assert scores(equal) == list(range(70))
    assert [len(b.score) for b in equal.batches(32)] == [32, 32, 6]


def test_shuffled_epochs(numbered_set):
    ds = loader.Dataset(numbered_set, "s", "train", equal_size=True)
    first = scores(ds, seed=1, epoch=0)
    assert first != list(range(70)) and sorted(first) == list(range(70))
    assert scores(ds, seed=1, epoch=0) == first
    assert scores(ds, seed=1, epoch=1) != first
    assert scores(ds, seed=2, epoch=0) != first
    # Runs with neighbouring seeds share no epoch order.
    assert scores(ds, seed=1, epoch=1) != scores(ds, seed=2, epoch=0)


def test_dataset_refusals(numbered_set):
    with pytest.raises(ValueError, match="no set"):
        loader.Dataset(numbered_set, "s", "val")
    with pytest.raises(ValueError, match="batch size"):
        next(loader.Dataset(numbered_set, "s", "train", equal_size=False).batches(0))
    path = numbered_set / "s" / "train.bin"
    data = bytearray(path.read_bytes())
    data[26] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256"):
        loader.Dataset(numbered_set, "s", "train", equal_size=False)


def test_train_size_must_be_chosen(numbered_set):
    # Refused before the file is read, which takes a while for a real train set.
    (numbered_set / "s" / "train.bin").unlink()
    with pytest.raises(ValueError, match="state equal_size"):
        loader.Dataset(numbered_set, "s", "train")


def test_equal_size_is_for_train_sets_only(numbered_set):
    info = json.loads((numbered_set / "dataset.json").read_text())
    info["files"]["s/val.bin"] = info["files"]["s/train.bin"]
    (numbered_set / "dataset.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="equal size"):
        loader.Dataset(numbered_set, "s", "val", equal_size=True)
