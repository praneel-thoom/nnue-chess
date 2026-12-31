"""Reads and writes the piece-square tables as the C++ header src/eval/hce/pst_tables.hpp."""

from __future__ import annotations

import re

import numpy as np

SHAPE = (2, 6, 64)  # phase, piece type, square
PHASES = ("Mg", "Eg")
PIECES = ("Pawn", "Knight", "Bishop", "Rook", "Queen", "King")

# The largest entry that passes the compile-time bound in src/eval/hce/hce.cpp, by which no
# evaluation can be taken for a mate score: 15 * 900 + 32 * 574 = 31868, below 32000 - 128.
LARGEST_ENTRY = 574

_TABLE = re.compile(r"inline constexpr Table k(\w+?)(Mg|Eg) = \{([^{}]*)\};")

_HEAD = """#pragma once

#include <array>

namespace engine::pst {

using Table = std::array<int, 64>;

// clang-format off
"""

# Which table belongs to which PieceType. The reader requires this text, because the names alone do
# not say in which order the engine indexes the tables.
_INDEX = """// Indexed by PieceType: pawn, knight, bishop, rook, queen, king.
inline constexpr std::array<Table, 6> kMidgame = {kPawnMg, kKnightMg, kBishopMg,
                                                  kRookMg, kQueenMg,  kKingMg};
inline constexpr std::array<Table, 6> kEndgame = {kPawnEg, kKnightEg, kBishopEg,
                                                  kRookEg, kQueenEg,  kKingEg};
"""

_TAIL = f"""// clang-format on

{_INDEX}
}}  // namespace engine::pst
"""


def check_entries(tables: np.ndarray) -> None:
    if tables.shape != SHAPE or not np.issubdtype(tables.dtype, np.integer):
        raise ValueError(f"tables must be integer {SHAPE}, not {tables.dtype} {tables.shape}")
    largest = int(np.abs(tables).max())
    # Refused, not clipped: a clipped entry is no longer the fitted optimum.
    if largest > LARGEST_ENTRY:
        raise ValueError(f"an entry of {largest} is above the engine's limit of {LARGEST_ENTRY}")


def read_header(text: str) -> np.ndarray:
    found = {}
    for piece, phase, body in _TABLE.findall(text):
        if (piece, phase) in found:
            raise ValueError(f"table k{piece}{phase} occurs twice")
        found[piece, phase] = [int(v) for v in body.split(",") if v.strip()]
    expected = [(piece, phase) for phase in PHASES for piece in PIECES]
    if sorted(found) != sorted(expected):
        raise ValueError(f"expected the 12 tables of the evaluation, found {sorted(found)}")
    for (piece, phase), values in found.items():
        if len(values) != 64:
            raise ValueError(f"table k{piece}{phase} has {len(values)} entries, not 64")
    if _INDEX not in text:
        raise ValueError("kMidgame and kEndgame do not list the tables in the known order")
    return np.array([found[name] for name in expected], dtype=np.int64).reshape(SHAPE)


def write_header(tables: np.ndarray, comment: list[str]) -> str:
    """The text of the header with `comment` above it, one string per line."""
    check_entries(tables)
    out = [f"// {line}".rstrip() + "\n" for line in comment]
    out.append(_HEAD)
    for piece, name in enumerate(PIECES):
        for phase, suffix in enumerate(PHASES):
            out.append(f"inline constexpr Table k{name}{suffix} = {{\n")
            for row in tables[phase, piece].reshape(8, 8):
                out.append("    " + " ".join(f"{v:4d}," for v in row) + "\n")
            out.append("};\n")
    out.append(_TAIL)
    text = "".join(out)
    if not np.array_equal(read_header(text), tables):
        raise ValueError("the written header does not read back as the same tables")
    return text


def table_hash(tables: np.ndarray) -> str:
    """64-bit FNV-1a over the 768 entries in decimal, each followed by a newline: midgame before
    endgame, then piece type, then square. Not a cryptographic hash. It is one that a C++ test can
    compute in a few lines, to pin the tables in the engine to the ones a report names."""
    value = 0xCBF29CE484222325
    for byte in "".join(f"{v}\n" for v in tables.ravel()).encode():
        value = ((value ^ byte) * 0x100000001B3) % 2**64
    return f"{value:016x}"
