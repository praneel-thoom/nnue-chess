#include "datagen/format.hpp"

#include <bit>
#include <limits>
#include <utility>

namespace engine::datagen {
namespace {

// Byte offsets of the fields (layout table in format.hpp).
constexpr std::size_t kOccupancy = 0;
constexpr std::size_t kPieces = 8;
constexpr std::size_t kState = 24;
constexpr std::size_t kScore = 26;
constexpr std::size_t kResult = 28;
constexpr std::size_t kFullmove = 29;
constexpr std::size_t kGameId = 30;

constexpr int kMaxPieces = 32;          // 16 bytes of 4-bit codes
constexpr unsigned kMaxHalfmove = 127;  // 7 bits of state
constexpr unsigned kMaxFullmove = 255;  // one byte

// Castling rights in state bits 1-4, in FEN order.
constexpr std::uint16_t kWhiteKingSide = 1u << 1;
constexpr std::uint16_t kWhiteQueenSide = 1u << 2;
constexpr std::uint16_t kBlackKingSide = 1u << 3;
constexpr std::uint16_t kBlackQueenSide = 1u << 4;
constexpr int kEpShift = 5;
constexpr int kHalfmoveShift = 9;

constexpr char kPieceLetters[] = "PNBRQKpnbrqk";  // indexed by code

// Bytes are assembled with shifts, not memcpy, so the stored order is little-endian on any host.
void put_le(Record& r, std::size_t at, std::uint64_t value, int bytes) {
  for (int i = 0; i < bytes; ++i) r[at + i] = static_cast<std::uint8_t>(value >> (8 * i));
}

std::uint64_t get_le(const Record& r, std::size_t at, int bytes) {
  std::uint64_t value = 0;
  for (int i = 0; i < bytes; ++i) value |= std::uint64_t{r[at + i]} << (8 * i);
  return value;
}

int nibble(const Record& r, int index) {
  const std::uint8_t byte = r[kPieces + index / 2];
  return index % 2 == 0 ? byte & 0x0F : byte >> 4;
}

}  // namespace

std::optional<Record> encode(const Position& pos, const Labels& labels) {
  const chess::Board& board = pos.raw();
  const std::uint64_t occupancy = board.occ().getBits();
  if (std::popcount(occupancy) > kMaxPieces) return std::nullopt;
  if (board.halfMoveClock() > kMaxHalfmove || board.fullMoveNumber() > kMaxFullmove) {
    return std::nullopt;
  }
  if (labels.score_white < std::numeric_limits<std::int16_t>::min() ||
      labels.score_white > std::numeric_limits<std::int16_t>::max()) {
    return std::nullopt;
  }
  if (static_cast<std::uint8_t>(labels.result) > static_cast<std::uint8_t>(Result::kWhiteWins)) {
    return std::nullopt;
  }

  Record r{};
  put_le(r, kOccupancy, occupancy, 8);

  // Squares in increasing order: lowest set bit first.
  int index = 0;
  for (std::uint64_t rest = occupancy; rest != 0; rest &= rest - 1, ++index) {
    const Square sq(std::countr_zero(rest));
    const Piece piece = board.at(sq);
    const int code = (piece.color() == Color::BLACK ? 6 : 0) + static_cast<int>(piece.type());
    r[kPieces + index / 2] |= static_cast<std::uint8_t>(index % 2 == 0 ? code : code << 4);
  }

  using Side = chess::Board::CastlingRights::Side;
  const auto rights = board.castlingRights();
  std::uint16_t state = board.sideToMove() == Color::BLACK ? 1 : 0;
  if (rights.has(Color::WHITE, Side::KING_SIDE)) state |= kWhiteKingSide;
  if (rights.has(Color::WHITE, Side::QUEEN_SIDE)) state |= kWhiteQueenSide;
  if (rights.has(Color::BLACK, Side::KING_SIDE)) state |= kBlackKingSide;
  if (rights.has(Color::BLACK, Side::QUEEN_SIDE)) state |= kBlackQueenSide;
  // Position keeps an en passant square only when a legal capture exists (D-013), so the file
  // alone is stored; the rank follows from the side to move.
  const Square ep = board.enpassantSq();
  if (ep != Square::NO_SQ) state |= static_cast<std::uint16_t>(((ep.index() & 7) + 1) << kEpShift);
  state |= static_cast<std::uint16_t>(board.halfMoveClock() << kHalfmoveShift);
  put_le(r, kState, state, 2);

  // Two's complement bit pattern of the int16 value.
  put_le(r, kScore, static_cast<std::uint16_t>(static_cast<std::int16_t>(labels.score_white)), 2);
  r[kResult] = static_cast<std::uint8_t>(labels.result);
  r[kFullmove] = static_cast<std::uint8_t>(board.fullMoveNumber());
  put_le(r, kGameId, labels.game_id, 2);
  return r;
}

std::optional<DecodedRecord> decode(const Record& r) {
  const std::uint64_t occupancy = get_le(r, kOccupancy, 8);
  const int count = std::popcount(occupancy);
  if (count > kMaxPieces) return std::nullopt;
  for (int i = 0; i < kMaxPieces; ++i) {
    const int code = nibble(r, i);
    if (i < count ? code > 11 : code != 0) return std::nullopt;
  }
  const auto state = static_cast<std::uint16_t>(get_le(r, kState, 2));
  const int ep_field = (state >> kEpShift) & 0xF;
  if (ep_field > 8) return std::nullopt;
  if (r[kResult] > static_cast<std::uint8_t>(Result::kWhiteWins)) return std::nullopt;
  if (r[kFullmove] == 0) return std::nullopt;

  // Codes by square, then the FEN board from rank 8 down to rank 1, as fen() writes it.
  int codes[64];
  int index = 0;
  for (int sq = 0; sq < 64; ++sq) codes[sq] = (occupancy >> sq) & 1 ? nibble(r, index++) : -1;

  std::string fen;
  for (int rank = 7; rank >= 0; --rank) {
    int empty = 0;
    for (int file = 0; file < 8; ++file) {
      const int code = codes[rank * 8 + file];
      if (code < 0) {
        ++empty;
        continue;
      }
      if (empty > 0) fen += static_cast<char>('0' + empty);
      empty = 0;
      fen += kPieceLetters[code];
    }
    if (empty > 0) fen += static_cast<char>('0' + empty);
    if (rank > 0) fen += '/';
  }

  const bool black_to_move = (state & 1) != 0;
  fen += black_to_move ? " b " : " w ";
  const std::size_t rights_start = fen.size();
  if (state & kWhiteKingSide) fen += 'K';
  if (state & kWhiteQueenSide) fen += 'Q';
  if (state & kBlackKingSide) fen += 'k';
  if (state & kBlackQueenSide) fen += 'q';
  if (fen.size() == rights_start) fen += '-';
  fen += ' ';
  if (ep_field == 0) {
    fen += '-';
  } else {
    // The side to move captures: onto rank 6 when White is to move, rank 3 when Black is.
    fen += static_cast<char>('a' + ep_field - 1);
    fen += black_to_move ? '3' : '6';
  }
  fen += ' ' + std::to_string(state >> kHalfmoveShift) + ' ' + std::to_string(r[kFullmove]);

  Labels labels;
  labels.score_white = static_cast<std::int16_t>(get_le(r, kScore, 2));
  labels.result = static_cast<Result>(r[kResult]);
  labels.game_id = static_cast<std::uint16_t>(get_le(r, kGameId, 2));
  return DecodedRecord{std::move(fen), labels};
}

}  // namespace engine::datagen
