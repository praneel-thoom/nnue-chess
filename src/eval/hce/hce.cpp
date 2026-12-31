#include "eval/hce/hce.hpp"

#include <algorithm>
#include <cstddef>

#include "eval/hce/pst_tables.hpp"
#include "eval/hce/untuned_tables.hpp"
#include "eval/material.hpp"
#include "search/score.hpp"

namespace engine {
namespace {

// The tables are stored as seen from the piece's own side with a1 = 0 (see pst_tables.hpp). White
// already looks from rank 1, so its square is the index. For Black, s ^ 56 flips the three rank
// bits and keeps the file, which turns rank 8 into rank 1: the same mirror as the NNUE feature
// index. The files are not mirrored, since a black piece on a8 is still on the queenside.
std::size_t index(Color color, Square sq) {
  const int s = sq.index();
  return static_cast<std::size_t>(color == Color::WHITE ? s : s ^ 56);
}

constexpr int largest_piece_value() {
  int largest = 0;
  for (const auto& [type, value] : kPieceValues) largest = std::max(largest, value);
  return largest;
}

constexpr int largest_entry() {
  int largest = 0;
  for (const auto* tables :
       {&pst::kMidgame, &pst::kEndgame, &pst::untuned::kMidgame, &pst::untuned::kEndgame}) {
    for (const pst::Table& table : *tables) {
      for (const int v : table) largest = std::max(largest, v < 0 ? -v : v);
    }
  }
  return largest;
}

// Bound on |evaluate_hce|. Each side has at most 15 pieces besides its king, so material is at
// most 15 times the largest value. Each side has at most 16 pieces, and enemy entries can be
// negative, so |mg| and |eg| are at most 32 times the largest entry; the taper is a weighted mean
// of the two and cannot exceed either. The search takes anything at or above kMate - kMaxPly for a
// mate, and scores must fit the int16 of a table entry.
constexpr int kBound = 15 * largest_piece_value() + 32 * largest_entry();
static_assert(kBound < kMate - kMaxPly, "an evaluation could be taken for a mate score");
static_assert(kBound <= 32767, "an evaluation could overflow int16");
// mg * phase stays far within int: 32 * largest entry times 24.
static_assert(32 * largest_entry() * kMaxPhase < 1'000'000);

constexpr int phase_weight(PieceType type) {
  if (type == PieceType::KNIGHT || type == PieceType::BISHOP) return 1;
  if (type == PieceType::ROOK) return 2;
  if (type == PieceType::QUEEN) return 4;
  return 0;  // pawns and kings
}

}  // namespace

int pst_mg(PieceType type, Color color, Square sq, HceTables tables) {
  const auto& midgame = tables == HceTables::kTuned ? pst::kMidgame : pst::untuned::kMidgame;
  return midgame[static_cast<std::size_t>(static_cast<int>(type))][index(color, sq)];
}

int pst_eg(PieceType type, Color color, Square sq, HceTables tables) {
  const auto& endgame = tables == HceTables::kTuned ? pst::kEndgame : pst::untuned::kEndgame;
  return endgame[static_cast<std::size_t>(static_cast<int>(type))][index(color, sq)];
}

int game_phase(const Position& pos) {
  int phase = 0;
  for (const PieceType type :
       {PieceType::KNIGHT, PieceType::BISHOP, PieceType::ROOK, PieceType::QUEEN}) {
    const int count =
        pos.raw().pieces(type, Color::WHITE).count() + pos.raw().pieces(type, Color::BLACK).count();
    phase += phase_weight(type) * count;
  }
  // Promotions can push the sum above the start position's 24. Without the cap the endgame weight
  // 24 - phase would turn negative.
  return std::min(phase, kMaxPhase);
}

int evaluate_hce(const Position& pos, HceTables tables) {
  // Own minus enemy, from the side to move, as in evaluate_material: both colours run through the
  // same code. A colour flip swaps which colour's pieces count as own, so mg and eg come out the
  // same (see the taper below).
  const Color us = pos.side_to_move();
  int mg = 0;
  int eg = 0;
  for (const Color color : {Color::WHITE, Color::BLACK}) {
    const int sign = color == us ? 1 : -1;
    for (const PieceType type : {PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
                                 PieceType::ROOK, PieceType::QUEEN, PieceType::KING}) {
      chess::Bitboard pieces = pos.raw().pieces(type, color);
      while (pieces) {
        const Square sq(static_cast<int>(pieces.pop()));
        mg += sign * pst_mg(type, color, sq, tables);
        eg += sign * pst_eg(type, color, sq, tables);
      }
    }
  }
  const int phase = game_phase(pos);
  // Integer division truncates toward zero in C++, so (-x) / 24 == -(x / 24). The same board with
  // the other side to move negates mg, eg and material and keeps the phase, so it gets exactly
  // the negated score. Floor division or a rounding offset such as + 12 would break that whenever
  // the sum is not a multiple of 24. The colour flip of INV-S5 (ranks mirrored, colours and side
  // to move exchanged) leaves mg, eg and material as they are, so it keeps the score under any
  // rounding.
  //
  // Material is added outside the division: its values are the same in both phases, so it needs
  // no taper, and keeping it out makes evaluate_hce - evaluate_material exactly the tapered table
  // part, which a test checks.
  const int tapered = (mg * phase + eg * (kMaxPhase - phase)) / kMaxPhase;
  return evaluate_material(pos) + tapered;
}

}  // namespace engine
