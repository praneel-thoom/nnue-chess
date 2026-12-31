"""Reading and writing the C++ table header."""

import numpy as np
import pytest
from tuner_samples import HEADER

from tuner import tables

TEXT = HEADER.read_text()


def test_reads_the_engine_header():
    entries = tables.read_header(TEXT)
    assert entries.shape == (2, 6, 64) and entries.size == 768
    # Midgame: pawn e4, knight a1, king g1. Endgame: pawn e7, king a1.
    assert [entries[0, 0, 28], entries[0, 1, 0], entries[0, 5, 6]] == [-39, -152, 35]
    assert [entries[1, 0, 52], entries[1, 5, 0]] == [146, -35]


def test_header_round_trip():
    rng = np.random.default_rng(1)
    entries = rng.integers(-574, 575, size=tables.SHAPE)
    entries[0, 1, 0], entries[1, 4, 63] = 574, -574  # the limit itself is allowed
    text = tables.write_header(entries, ["Made by a test.", "", "K 200"])
    assert text.startswith("// Made by a test.\n//\n// K 200\n#pragma once\n")
    np.testing.assert_array_equal(tables.read_header(text), entries)


def test_layout_is_that_of_the_engine_header():
    # Everything below the comment, so the generated file can take the place of the present one.
    written = tables.write_header(tables.read_header(TEXT), [])
    assert written == TEXT[TEXT.index("#pragma once") :]


@pytest.mark.parametrize("value", [575, -575])
def test_entries_above_the_limit_are_refused(value):
    entries = np.zeros(tables.SHAPE, dtype=np.int64)
    entries[1, 2, 40] = value
    with pytest.raises(ValueError, match=r"575.*574"):
        tables.write_header(entries, [])


def test_the_limit_is_the_largest_the_engine_accepts():
    # src/eval/hce/hce.cpp: 15 * 900 + 32 * largest < kMate - kMaxPly = 32000 - 128.
    assert 15 * 900 + 32 * tables.LARGEST_ENTRY < 32000 - 128
    assert 15 * 900 + 32 * (tables.LARGEST_ENTRY + 1) >= 32000 - 128


def test_only_whole_numbers_are_written():
    with pytest.raises(ValueError, match="integer"):
        tables.write_header(np.zeros(tables.SHAPE), [])


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Table kRookEg", "Table kRookXg"),  # a table missing
        ("Table kRookEg", "Table kRookMg"),  # a table twice
        ("    -152,  -79,", "     -79,"),  # 63 entries
        ("kPawnMg, kKnightMg,", "kKnightMg, kPawnMg,"),  # indexed in another order
    ],
)
def test_a_header_of_another_shape_is_refused(old, new):
    assert old in TEXT
    with pytest.raises(ValueError):
        tables.read_header(TEXT.replace(old, new, 1))


def test_table_hash_depends_on_every_entry_and_its_place():
    entries = tables.read_header(TEXT)
    known = tables.table_hash(entries)
    assert len(known) == 16
    changed = entries.copy()
    changed[1, 5, 63] += 1
    assert tables.table_hash(changed) != known
    assert tables.table_hash(entries[::-1]) != known


def test_table_hash_of_a_known_text():
    # FNV-1a, 64 bits, over "0\n" 768 times, computed here with the definition's two steps.
    value = 0xCBF29CE484222325
    for byte in b"0\n" * 768:
        value = ((value ^ byte) * 0x100000001B3) % 2**64
    assert tables.table_hash(np.zeros(tables.SHAPE, dtype=np.int64)) == f"{value:016x}"
