"""Training record format: one position with its labels in 32 bytes (spec Section 3, INV-D1).

The same layout as src/datagen/format.hpp, which holds the layout table. The shared fixture
tests/data/format_fixture.{fen,bin} is checked by both implementations.

Score and result are stored from White's side (INV-D2): result 0 black wins, 1 draw, 2 white wins.
Conversion to the side to move belongs to the loader, not to this module.

FENs are read and written in the engine's form: six fields, castling letters in the order KQkq,
an en passant square only when a legal capture exists (the encoder trusts its input on that).
"""

import operator
import struct
from typing import NamedTuple

RECORD_BYTES = 32

PIECE_LETTERS = "PNBRQKpnbrqk"  # index = colour * 6 + type, P N B R Q K = 0..5
CASTLING_BITS = (("K", 1 << 1), ("Q", 1 << 2), ("k", 1 << 3), ("q", 1 << 4))
EP_SHIFT = 5
HALFMOVE_SHIFT = 9
MAX_PIECES = 32
MAX_HALFMOVE = 127
MAX_FULLMOVE = 255

# state, score, result, fullmove, game id: bytes 24-31, little-endian
_TAIL = struct.Struct("<HhBBH")


class Decoded(NamedTuple):
    fen: str
    score: int
    result: int
    game_id: int


def _counter(text: str, low: int, high: int, name: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise ValueError(f"{name} is not a number: {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise ValueError(f"{name} {value} outside {low}..{high}")
    return value


def _integer(value, name: str) -> int:
    # operator.index accepts int and numpy integers but not floats, strings or None, which would
    # otherwise reach struct.pack and fail with struct.error instead of ValueError.
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{name} is not an integer: {value!r}") from None


def encode(fen: str, score: int, result: int, game_id: int) -> bytes:
    """Returns the 32-byte record. Raises ValueError if the input does not fit the layout."""
    fields = fen.split(" ")
    if len(fields) != 6:
        raise ValueError(f"expected 6 FEN fields: {fen!r}")
    board, stm, rights, ep, halfmove_text, fullmove_text = fields

    ranks = board.split("/")
    if len(ranks) != 8:
        raise ValueError(f"expected 8 ranks: {board!r}")
    squares: dict[int, int] = {}
    for row, text in enumerate(ranks):
        rank = 7 - row  # FEN lists rank 8 first; a1 = 0
        file = 0
        for ch in text:
            if ch in "12345678":
                file += int(ch)
            elif ch in PIECE_LETTERS:
                if file > 7:
                    raise ValueError(f"rank too long: {text!r}")
                squares[rank * 8 + file] = PIECE_LETTERS.index(ch)
                file += 1
            else:
                raise ValueError(f"bad character {ch!r} in {text!r}")
        if file != 8:
            raise ValueError(f"rank does not have 8 squares: {text!r}")
    if len(squares) > MAX_PIECES:
        raise ValueError(f"{len(squares)} pieces, at most {MAX_PIECES}")

    occupancy = 0
    pieces = bytearray(16)
    for index, square in enumerate(sorted(squares)):
        occupancy |= 1 << square
        code = squares[square]
        pieces[index // 2] |= code if index % 2 == 0 else code << 4

    if stm not in ("w", "b"):
        raise ValueError(f"bad side to move: {stm!r}")
    state = 1 if stm == "b" else 0

    letters = "".join(letter for letter, _ in CASTLING_BITS)
    canonical = "".join(letter for letter in letters if letter in rights)
    if rights != "-" and rights != canonical:
        raise ValueError(f"castling must be '-' or a subset of KQkq in that order: {rights!r}")
    for letter, bit in CASTLING_BITS:
        if letter in rights:
            state |= bit

    if ep != "-":
        # The side to move captures onto rank 6 (White) or rank 3 (Black).
        expected_rank = "3" if stm == "b" else "6"
        if len(ep) != 2 or ep[0] not in "abcdefgh" or ep[1] != expected_rank:
            raise ValueError(f"bad en passant square {ep!r} with {stm} to move")
        state |= ("abcdefgh".index(ep[0]) + 1) << EP_SHIFT

    halfmove = _counter(halfmove_text, 0, MAX_HALFMOVE, "halfmove clock")
    state |= halfmove << HALFMOVE_SHIFT
    # Fullmove 0 is excluded: the engine's FEN parser turns it into 1.
    fullmove = _counter(fullmove_text, 1, MAX_FULLMOVE, "fullmove number")

    score = _integer(score, "score")
    result = _integer(result, "result")
    game_id = _integer(game_id, "game id")
    if not -(1 << 15) <= score < (1 << 15):
        raise ValueError(f"score {score} does not fit in int16")
    if result not in (0, 1, 2):
        raise ValueError(f"result {result} not in 0, 1, 2")
    if not 0 <= game_id < (1 << 16):
        raise ValueError(f"game id {game_id} does not fit in u16")

    return (
        occupancy.to_bytes(8, "little")
        + bytes(pieces)
        + _TAIL.pack(state, score, result, fullmove, game_id)
    )


def decode(record: bytes) -> Decoded:
    """Returns the FEN and labels. Raises ValueError if the bytes are not a well-formed record.

    Legality of the position is not checked; the engine's FEN parser does that.
    """
    if len(record) != RECORD_BYTES:
        raise ValueError(f"record has {len(record)} bytes, expected {RECORD_BYTES}")
    occupancy = int.from_bytes(record[0:8], "little")
    count = occupancy.bit_count()
    if count > MAX_PIECES:
        raise ValueError(f"{count} occupied squares, at most {MAX_PIECES}")

    codes = []
    for index in range(MAX_PIECES):
        byte = record[8 + index // 2]
        code = byte & 0x0F if index % 2 == 0 else byte >> 4  # low nibble first
        if index < count:
            if code > 11:
                raise ValueError(f"piece code {code} at index {index}")
            codes.append(code)
        elif code != 0:
            raise ValueError(f"unused nibble {index} is {code}, expected 0")

    state, score, result, fullmove, game_id = _TAIL.unpack(record[24:32])
    ep_field = (state >> EP_SHIFT) & 0xF
    if ep_field > 8:
        raise ValueError(f"en passant field {ep_field} above 8")
    if result > 2:
        raise ValueError(f"result {result} not in 0, 1, 2")
    if fullmove == 0:
        raise ValueError("fullmove 0")

    by_square = {}
    next_code = iter(codes)
    for square in range(64):
        if occupancy >> square & 1:
            by_square[square] = next(next_code)

    rows = []
    for rank in range(7, -1, -1):
        row = ""
        empty = 0
        for file in range(8):
            code = by_square.get(rank * 8 + file)
            if code is None:
                empty += 1
                continue
            if empty:
                row += str(empty)
                empty = 0
            row += PIECE_LETTERS[code]
        if empty:
            row += str(empty)
        rows.append(row)

    black = state & 1 == 1
    rights = "".join(letter for letter, bit in CASTLING_BITS if state & bit) or "-"
    ep = "-" if ep_field == 0 else "abcdefgh"[ep_field - 1] + ("3" if black else "6")
    halfmove = state >> HALFMOVE_SHIFT
    fen = f"{'/'.join(rows)} {'b' if black else 'w'} {rights} {ep} {halfmove} {fullmove}"
    return Decoded(fen, score, result, game_id)
