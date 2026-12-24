// Training record format: one position with its labels in 32 bytes (spec Section 3, INV-D1,
// INV-D2). train/data/format.py implements the same layout; tests/data/format_fixture.* is the
// shared fixture that both decoders must agree on.
//
// Layout, all multi-byte fields little-endian:
//
//   bytes  0-7   occupancy  u64, bit s set if square s (a1 = 0, h8 = 63) holds a piece
//   bytes  8-23  pieces     one 4-bit code per set bit of occupancy, in increasing square order,
//                           low nibble first; code = colour * 6 + type, with type P N B R Q K =
//                           0..5 and colour white 0, black 1; unused nibbles are 0
//   bytes 24-25  state      bit 0 side to move (1 = black); bits 1-4 castling K, Q, k, q;
//                           bits 5-8 en passant file + 1 (0 = none); bits 9-15 halfmove clock
//   bytes 26-27  score      int16, centipawns from White
//   byte  28     result     0 black wins, 1 draw, 2 white wins (from White)
//   byte  29     fullmove   u8, the FEN fullmove number
//   bytes 30-31  game id    u16, low 16 bits of the global game index
//
// Score and result are stored from White's side only (INV-D2). Converting a search score from the
// side to move happens in the datagen writer, never here, and back to the side to move only in the
// loader.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "board/position.hpp"

namespace engine::datagen {

inline constexpr std::size_t kRecordBytes = 32;
using Record = std::array<std::uint8_t, kRecordBytes>;

// The stored byte values.
enum class Result : std::uint8_t { kBlackWins = 0, kDraw = 1, kWhiteWins = 2 };

// Everything stored besides the position. All from White's side (INV-D2).
struct Labels {
  int score_white = 0;  // must fit in int16
  Result result = Result::kDraw;
  std::uint16_t game_id = 0;

  bool operator==(const Labels&) const = default;
};

struct DecodedRecord {
  // Six fields, written as Position::fen() writes them. For a record made by encode() this is
  // exactly the encoded position's fen() (INV-D1).
  std::string fen;
  Labels labels;
};

// Returns nullopt if the position or labels do not fit the layout: halfmove clock above 127,
// fullmove number above 255, more than 32 pieces, a score outside int16, or a result that is not
// one of the three enumerators. A Position made by from_fen or by legal moves never has more than
// 32 pieces; the check guards the nibble array.
std::optional<Record> encode(const Position& pos, const Labels& labels);

// Returns nullopt if the bytes are not a well-formed record: more than 32 occupied squares, a
// piece code above 11, a non-zero unused nibble, an en passant field above 8, a result above 2,
// or fullmove 0 (which from_fen would turn into 1, so the FEN could not round trip). Legality of
// the position is not checked here: Position::from_fen of the returned FEN does that.
std::optional<DecodedRecord> decode(const Record& record);

}  // namespace engine::datagen
