"""INV-D1 and INV-D2 for the 32-byte training record, from Python (train/data/format.py).

The shared fixture tests/data/format_fixture.{fen,bin} holds one record per line of the .fen file,
"<fen>;<score>;<result>;<game id>", with every FEN written as the engine's Position::fen() writes
it (tests/unit/format_test.cpp checks that). Both decoders must agree on it, both ways.

The .bin file was written by the Python encoder from the .fen file. To rebuild it after editing
the .fen file, run this from train/ (without the indentation it has here):

    uv run python -c '
    from pathlib import Path
    from data.format import encode
    d = Path("../tests/data")
    lines = (d / "format_fixture.fen").read_text().splitlines()
    rows = (line.split(";") for line in lines)
    records = (encode(f, int(s), int(r), int(g)) for f, s, r, g in rows)
    (d / "format_fixture.bin").write_bytes(b"".join(records))
    '

The C++ test then checks that its own encoder produces the same bytes.

Two records are also written out byte by byte below, from the layout table in
src/datagen/format.hpp alone, independent of either encoder.
"""

from pathlib import Path

import pytest

from data import format as fmt

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "data"

# The startpos board after 1. Nf3 Nf6 2. Ng1 Ng8: all 32 pieces.
HAND_A_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3"
HAND_A_LABELS = (25, 1, 0x1234)
HAND_A_BYTES = bytes(
    [
        # occupancy 0xFFFF00000000FFFF, little-endian
        0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF,
        # a1-h1 R N B Q K B N R = 3 1 2 4 5 2 1 3, low nibble first
        0x13, 0x42, 0x25, 0x31,
        # a2-h2 white pawns (0)
        0x00, 0x00, 0x00, 0x00,
        # a7-h7 black pawns (6)
        0x66, 0x66, 0x66, 0x66,
        # a8-h8 r n b q k b n r = 9 7 8 10 11 8 7 9
        0x79, 0xA8, 0x8B, 0x97,
        # state 0x081E: white to move, KQkq, no en passant, halfmove 4
        0x1E, 0x08,
        # score +25
        0x19, 0x00,
        # result draw, fullmove 3
        0x01, 0x03,
        # game id 0x1234
        0x34, 0x12,
    ]
)  # fmt: skip

# Black to move, en passant on e3, negative score, unused nibbles.
HAND_B_FEN = "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 37"
HAND_B_LABELS = (-150, 0, 0xBEEF)
HAND_B_BYTES = bytes(
    [
        # occupancy: e1, d4, e4, e8 = 0x1000000018000010
        0x10, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x10,
        # K(5) p(6), P(0) k(11), then zeros
        0x65, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        # state 0x00A1: black to move, no castling, en passant file e stored as 5, halfmove 0
        0xA1, 0x00,
        # score -150 = 0xFF6A
        0x6A, 0xFF,
        # result black wins, fullmove 37
        0x00, 0x25,
        # game id 0xBEEF
        0xEF, 0xBE,
    ]
)  # fmt: skip


def read_fixture():
    lines = (FIXTURE_DIR / "format_fixture.fen").read_text().splitlines()
    data = (FIXTURE_DIR / "format_fixture.bin").read_bytes()
    assert len(data) % fmt.RECORD_BYTES == 0
    records = [data[i : i + fmt.RECORD_BYTES] for i in range(0, len(data), fmt.RECORD_BYTES)]
    parsed = []
    for line in lines:
        fen, score, result, game_id = line.split(";")
        parsed.append((fen, int(score), int(result), int(game_id)))
    return parsed, records


@pytest.mark.parametrize(
    ("fen", "labels", "record"),
    [(HAND_A_FEN, HAND_A_LABELS, HAND_A_BYTES), (HAND_B_FEN, HAND_B_LABELS, HAND_B_BYTES)],
    ids=["A", "B"],
)
def test_hand_written_bytes(fen, labels, record):
    assert fmt.encode(fen, *labels) == record
    decoded = fmt.decode(record)
    assert decoded.fen == fen
    assert (decoded.score, decoded.result, decoded.game_id) == labels


def test_fixture_both_ways():
    lines, records = read_fixture()
    assert lines
    assert len(lines) == len(records)
    for number, ((fen, score, result, game_id), record) in enumerate(zip(lines, records), 1):
        assert fmt.encode(fen, score, result, game_id) == record, f"line {number}: {fen}"
        decoded = fmt.decode(record)
        assert decoded == fmt.Decoded(fen, score, result, game_id), f"line {number}"
        assert fmt.encode(*decoded) == record, f"line {number}"


@pytest.mark.parametrize(
    ("board", "rights", "state_white"),
    [
        ("4k3/8/8/8/8/8/8/4K2R", "K", 0x02),
        ("4k3/8/8/8/8/8/8/R3K3", "Q", 0x04),
        ("4k2r/8/8/8/8/8/8/4K3", "k", 0x08),
        ("r3k3/8/8/8/8/8/8/4K3", "q", 0x10),
    ],
)
def test_score_and_result_do_not_depend_on_side_to_move(board, rights, state_white):
    # One castling right per case, so state byte 24 also pins that right's bit on its own
    # (bit 0 side to move, bits 1-4 K Q k q), independent of the encoders and the fixture.
    white = fmt.encode(f"{board} w {rights} - 0 30", -321, 2, 7)
    black = fmt.encode(f"{board} b {rights} - 0 30", -321, 2, 7)
    assert white[24:26] == bytes([state_white, 0x00])
    assert black[24:26] == bytes([state_white | 0x01, 0x00])
    assert white[26:29] == black[26:29] == bytes([0xBF, 0xFE, 0x02])


@pytest.mark.parametrize(
    ("fen", "score", "result"),
    [
        ("4k3/8/8/8/8/8/8/4K3 w - - 128 1", 0, 1),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 256", 0, 1),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 0", 0, 1),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 32768, 1),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", -32769, 1),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 0, 3),
        ("4k3/8/8/8/8/8/8/4K3 w - e3 0 1", 0, 1),
        ("4k3/8/8/8/8/8/8/4K3 w KK - 0 1", 0, 1),
        ("4k3/8/8/8/8/8/8/4K3 w - -", 0, 1),
        ("4k3/8/8/8/8/8/8/4X3 w - - 0 1", 0, 1),
        ("4k3/8/8/8/8/8/8/4K4 w - - 0 1", 0, 1),
        ("4k3/8/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1", 0, 1),
        ("QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/QQQQQQQQ/8/8/k6K w - - 0 1", 0, 1),
    ],
)
def test_encode_rejects_bad_input(fen, score, result):
    with pytest.raises(ValueError):
        fmt.encode(fen, score, result, 0)


@pytest.mark.parametrize(
    ("score", "result", "game_id"),
    [(1.5, 1, 0), (0, 1.0, 0), (0, 1, 1.5), ("1", 1, 0), (0, None, 0), (0, 1, "7")],
)
def test_encode_rejects_non_integer_labels(score, result, game_id):
    with pytest.raises(ValueError):
        fmt.encode("4k3/8/8/8/8/8/8/4K3 w - - 0 1", score, result, game_id)


def corrupt(record: bytes, index: int, value: int) -> bytes:
    out = bytearray(record)
    out[index] = value
    return bytes(out)


@pytest.mark.parametrize(
    "record",
    [
        corrupt(HAND_B_BYTES, 10, 0x01),  # unused nibble
        corrupt(HAND_B_BYTES, 8, 0x6C),  # piece code 12
        corrupt(HAND_B_BYTES, 8, 0x6F),  # piece code 15
        corrupt(corrupt(HAND_B_BYTES, 24, 0x21), 25, 0x01),  # en passant field 9
        corrupt(HAND_B_BYTES, 28, 3),  # result 3
        corrupt(HAND_B_BYTES, 29, 0),  # fullmove 0
        corrupt(HAND_A_BYTES, 2, 0x01),  # 33 occupied squares
        HAND_A_BYTES[:31],  # short
    ],
    ids=[
        "unused-nibble",
        "code-12",
        "code-15",
        "ep-9",
        "result-3",
        "fullmove-0",
        "33-squares",
        "short",
    ],
)
def test_decode_rejects_malformed_records(record):
    with pytest.raises(ValueError):
        fmt.decode(record)
