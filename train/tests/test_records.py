"""Reading a shard against its manifest: field layout, validation and the full game index."""

import numpy as np
import pytest
from data_samples import TINY, encode_rows, rows_run, write_run

from data import format as fmt
from data import records as rec


@pytest.fixture
def tiny_run(tmp_path):
    return rows_run(tmp_path, "tiny", TINY)


def test_fields_agree_with_the_format_module(tiny_run):
    shard = rec.load_shard("tiny", *tiny_run)
    data = encode_rows(TINY)
    assert shard.records.tobytes() == data
    for i, row in enumerate(shard.records):
        decoded = fmt.decode(data[32 * i : 32 * i + 32])
        assert (row["score"], row["result"], row["game_id"]) == decoded[1:]
        assert row["fullmove"] == int(decoded.fen.split()[5])


def test_full_game_index_past_65536(tiny_run):
    shard = rec.load_shard("tiny", *tiny_run)
    assert shard.games.tolist() == [row[0] for row in TINY]
    # Games 10 and 65546 store the same 16 bits and are still two games.
    assert shard.records["game_id"][0] == shard.records["game_id"][5] == 10
    assert shard.games[0] == 10 and shard.games[5] == 65546


def test_first_game_past_65536():
    ids = np.array([5, 5, 7], dtype=np.uint16)
    assert rec.full_game_index(ids, 65541).tolist() == [65541, 65541, 65543]


def test_first_game_must_match_the_id():
    with pytest.raises(ValueError, match="first game"):
        rec.full_game_index(np.array([5], dtype=np.uint16), 6)


def test_only_shard_zero_is_read(tiny_run):
    run, manifest = tiny_run
    manifest.write_text(
        manifest.read_text()
        + f"shard-0001.bin sha256 {'0' * 64} records 9 games 1 first 1 last 1\n"
    )
    (run / "shard-0001.bin").write_bytes(b"not records")
    assert len(rec.load_shard("tiny", run, manifest).records) == 14


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("sha256 ", "sha256 0", "manifest line"),
        ("records 14", "records 13", "records"),
        ("games 5", "games 4", "games"),
        ("last 65550", "last 65551", "last game"),
        ("first 10 ", "first 11 ", "first game"),
        ("shard-0000.bin", "shard-0002.bin", "shard-0000.bin"),
    ],
)
def test_manifest_mismatch_is_refused(tiny_run, old, new, message):
    run, manifest = tiny_run
    text = manifest.read_text()
    assert old in text
    manifest.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=message):
        rec.load_shard("tiny", run, manifest)


def test_changed_shard_byte_is_refused(tiny_run):
    run, manifest = tiny_run
    data = bytearray((run / "shard-0000.bin").read_bytes())
    data[26] ^= 1  # a score bit: still a well-formed record
    (run / "shard-0000.bin").write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256"):
        rec.load_shard("tiny", run, manifest)


# Bytes set in record B, which has 3 pieces, each making it malformed.
@pytest.mark.parametrize(
    "changes",
    [
        {8: 0x0C},  # piece code 12
        {9: 0x10},  # nibble 3 is unused and must be 0
        {24: 0x20, 25: 0x01},  # en passant field 9
        {28: 3},  # result
        {29: 0},  # full move
        dict.fromkeys(range(8), 0xFF),  # more than 32 pieces
    ],
)
def test_malformed_records_are_refused(tmp_path, changes):
    bad = bytearray(encode_rows(TINY[:3]))
    for offset, value in changes.items():
        bad[32 + offset] = value
    with pytest.raises(ValueError):
        fmt.decode(bytes(bad[32:64]))
    run, manifest = write_run(tmp_path, "bad", [(bytes(bad), [10, 10, 10])])
    with pytest.raises(ValueError, match="1 malformed records, the first at index 1"):
        rec.load_shard("bad", run, manifest)


def test_validation_covers_every_chunk():
    data = np.frombuffer(encode_rows(TINY), dtype=rec.RECORD).copy()
    rec.check_records(data, chunk=4)
    data["result"][[6, 13]] = 7
    with pytest.raises(ValueError, match="2 malformed records, the first at index 6"):
        rec.check_records(data, chunk=4)
