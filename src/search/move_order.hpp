// Move ordering: which move of a node to search first (docs/decisions.md D-018).
//
// Alpha-beta cuts off most when the best move comes first. By itself the order changes no score,
// only the number of nodes. With late move reductions it can change scores too, because a move's
// place in the order decides whether it is searched less deeply (D-042).
#pragma once

#include <array>
#include <cstdint>

#include "board/position.hpp"

namespace engine {

// Two quiet moves that caused a cutoff at the same ply. Neighbouring positions at one ply usually
// differ by a single move, so what refuted one often refutes the next.
class Killers {
 public:
  void add(Move move);
  Move first() const { return moves_[0]; }
  Move second() const { return moves_[1]; }

 private:
  // The latest first. NO_MOVE marks a free place; it equals no legal move.
  std::array<Move, 2> moves_ = {Move(Move::NO_MOVE), Move(Move::NO_MOVE)};
};

// How often a quiet move, given by side, from and to, has caused cutoffs anywhere in the tree.
class History {
 public:
  // Highest value that an entry can reach. All ranks must fit the 16-bit score of a library move,
  // so this leaves the range above it to killers, captures and the first move.
  static constexpr int kMax = 16000;

  void add_cutoff(Color side, Move move, int depth);
  // From 0 to kMax.
  int value(Color side, Move move) const;

 private:
  using FromTo = std::array<std::array<std::int16_t, 64>, 64>;
  std::array<FromTo, 2> values_ = {};
};

// Neither a capture nor a promotion. Castling is quiet.
bool is_quiet(const Position& pos, Move move);

// Writes a rank into the score field of every move, which move equality ignores. From the highest:
//   1. `first`, if it is in the list. A move that is not in the list has no effect.
//   2. Captures, en passant included, and queen promotions: most gain, then cheapest attacker.
//   3. The two killers.
//   4. Other quiet moves by history.
//   5. Underpromotions, capturing or not.
void score_moves(const Position& pos, MoveList& moves, Move first, const Killers& killers,
                 const History& history);

// Moves the highest ranked of the moves from `index` on to `index` and returns it. Of equal moves
// the first in generator order is taken. Calling it for index 0, 1, 2 and so on gives every move
// once.
Move pick_move(MoveList& moves, int index);

}  // namespace engine
