#include "search/move_order.hpp"

#include <algorithm>
#include <cassert>

namespace engine {
namespace {

// Ranks, all within int16. Quiet moves take 0 to History::kMax.
constexpr int kFirstMove = 32767;
constexpr int kCaptureBase = 20000;
constexpr int kKiller1 = History::kMax + 2;
constexpr int kKiller2 = History::kMax + 1;
constexpr int kUnderpromotion = -1;

// More than the number of piece types, so that the attacker decides only between equal gains.
constexpr int kGainStep = 8;
// A queen for a queen with promotion: 9 for the capture and 8 for the new queen.
constexpr int kMaxGain = 9 + 8;
static_assert(kCaptureBase + kMaxGain * kGainStep < kFirstMove);
// The lowest capture gains a pawn and is made by a king, whose index is 5.
static_assert(kCaptureBase + kGainStep - 5 > kKiller1);

// Coarse on purpose, and independent of the evaluation: a knight and a bishop count the same, so
// the attacker decides between them.
int capture_value(PieceType type) {
  switch (type.internal()) {
    case PieceType::underlying::PAWN:
      return 1;
    case PieceType::underlying::KNIGHT:
    case PieceType::underlying::BISHOP:
      return 3;
    case PieceType::underlying::ROOK:
      return 5;
    case PieceType::underlying::QUEEN:
      return 9;
    default:
      return 0;  // no piece; a king is never captured
  }
}

bool is_quiet(const MoveFacts& facts) {
  return facts.captured == Piece::NONE && facts.promotion == Piece::NONE;
}

int rank(const Position& pos, Move move, Move first, const Killers& killers,
         const History& history) {
  if (move == first) return kFirstMove;
  // The facts, not the target square: the library encodes castling as king takes own rook, and
  // the target of an en passant capture is empty.
  const MoveFacts facts = pos.move_facts(move);
  if (is_quiet(facts)) {
    if (move == killers.first()) return kKiller1;
    if (move == killers.second()) return kKiller2;
    return history.value(pos.side_to_move(), move);
  }
  int gain = facts.captured == Piece::NONE ? 0 : capture_value(facts.captured.type());
  if (facts.promotion != Piece::NONE) {
    // Almost never better than the queen, which is searched near the front.
    if (facts.promotion.type() != PieceType::QUEEN) return kUnderpromotion;
    gain += capture_value(PieceType::QUEEN) - capture_value(PieceType::PAWN);
  }
  // The cheapest attacker first, because it loses least if it is recaptured. The piece types are
  // numbered from pawn to king in that order.
  return kCaptureBase + gain * kGainStep - static_cast<int>(facts.moved.type());
}

}  // namespace

void Killers::add(Move move) {
  // Otherwise one move could fill both places.
  if (move == moves_[0]) return;
  moves_[1] = moves_[0];
  moves_[0] = move;
}

void History::add_cutoff(Color side, Move move, int depth) {
  // A cutoff at a high depth saved more work, so it counts more. The cap keeps one cutoff from
  // outweighing everything learned before.
  constexpr int kMaxBonus = 400;
  const int bonus = std::min(depth * depth, kMaxBonus);
  std::int16_t& entry = values_[side][move.from().index()][move.to().index()];
  // The growth shrinks as the entry nears kMax, so it approaches kMax without a clamp and without
  // passing it. The product is at most 400 * 16000, far within int.
  entry = static_cast<std::int16_t>(entry + bonus - entry * bonus / kMax);
  assert(entry >= 0 && entry <= kMax);
}

int History::value(Color side, Move move) const {
  return values_[side][move.from().index()][move.to().index()];
}

bool is_quiet(const Position& pos, Move move) {
  return is_quiet(pos.move_facts(move));
}

void score_moves(const Position& pos, MoveList& moves, Move first, const Killers& killers,
                 const History& history) {
  for (Move& move : moves) {
    move.setScore(static_cast<std::int16_t>(rank(pos, move, first, killers, history)));
  }
}

// Selecting one move at a time costs less than sorting the list, because a cutoff often comes
// after the first few moves.
Move pick_move(MoveList& moves, int index) {
  Move* const begin = moves.begin() + index;
  Move* const best = std::max_element(
      begin, moves.end(), [](const Move& a, const Move& b) { return a.score() < b.score(); });
  // A rotation, unlike a swap, keeps the other moves in generator order, which breaks ties.
  std::rotate(begin, best, best + 1);
  return *begin;
}

}  // namespace engine
