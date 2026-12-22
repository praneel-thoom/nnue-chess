// An exhaustive mate prover for test positions. It uses only Position (legal moves, make, unmake,
// check), and shares no code with src/search or src/eval, so that expected mate distances do not
// come from the search they check.
//
// Mate within n means that the side to move can force checkmate with at most n of its own moves,
// whatever the defence. It is an AND-OR search over all legal moves: some move of the attacker must
// leave the defender either checkmated, or with legal moves all of which allow mate within n - 1.
// A move that stalemates the defender is not a mate.
//
// Draw rules are ignored, which is sound only under these preconditions:
//   - The halfmove clock is 0 at the root, so the 50-move rule cannot apply within 10 moves.
//   - Repetition: along a shortest forced mate the distance to mate falls with every move, so no
//     position repeats, and a defender who repeats only reaches positions with the same or a
//     longer distance, which are already counted.
//   - Insufficient material: where it applies, no mate exists at all, so the prover also finds
//     none there.
// Because history does not matter under them, results are cached by Zobrist key.
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "board/position.hpp"

namespace engine::testing {

class MateProver {
 public:
  // True if the side to move can force mate within `n` moves (n at least 1).
  bool mates_within(Position& pos, int n) {
    require_clock_zero(pos);
    return wins(pos, n);
  }

  // True if the side to move is checkmated now, or, with `n` at least 1, every legal move allows
  // the opponent mate within `n`. A stalemate is never mated.
  bool mated_within(Position& pos, int n) {
    require_clock_zero(pos);
    return loses(pos, n);
  }

  // The smallest n from 1 to `max_n` with mates_within(pos, n), or 0 if none.
  int mate_distance(Position& pos, int max_n) {
    require_clock_zero(pos);
    for (int n = 1; n <= max_n; ++n) {
      if (wins(pos, n)) return n;
    }
    return 0;
  }

  // The smallest n from 0 to `max_n` with mated_within(pos, n), or -1 if none.
  int mated_distance(Position& pos, int max_n) {
    require_clock_zero(pos);
    for (int n = 0; n <= max_n; ++n) {
      if (loses(pos, n)) return n;
    }
    return -1;
  }

  // Every root move, in UCI text and sorted, after which the opponent is mated within n - 1:
  // the moves that keep a mate in n.
  std::vector<std::string> key_moves(Position& pos, int n) {
    require_clock_zero(pos);
    std::vector<std::string> keys;
    MoveList moves;
    pos.legal_moves(moves);
    for (const Move move : moves) {
      pos.make(move);
      const bool kept = loses(pos, n - 1);
      pos.unmake();
      if (kept) keys.push_back(Position::to_uci(move));
    }
    std::sort(keys.begin(), keys.end());
    return keys;
  }

  // Every move of the side to move, sorted, after which the opponent can still force mate within
  // n: the defences that delay a mate in n longest when the side to move is mated in exactly n.
  std::vector<std::string> longest_defences(Position& pos, int n) {
    require_clock_zero(pos);
    std::vector<std::string> defences;
    MoveList moves;
    pos.legal_moves(moves);
    for (const Move move : moves) {
      pos.make(move);
      const bool longest = !wins(pos, n - 1);
      pos.unmake();
      if (longest) defences.push_back(Position::to_uci(move));
    }
    std::sort(defences.begin(), defences.end());
    return defences;
  }

  std::uint64_t nodes() const { return nodes_; }

 private:
  static void require_clock_zero(const Position& pos) {
    if (pos.halfmove_clock() != 0) {
      throw std::invalid_argument("mate prover: the halfmove clock must be 0: " + pos.fen());
    }
  }

  bool wins(Position& pos, int n) {
    if (n < 1) return false;
    const auto key = std::make_pair(pos.key(), n);
    if (const auto it = wins_.find(key); it != wins_.end()) return it->second;
    ++nodes_;
    bool result = false;
    MoveList moves;
    pos.legal_moves(moves);
    for (const Move move : moves) {
      pos.make(move);
      result = loses(pos, n - 1);
      pos.unmake();
      if (result) break;
    }
    wins_[key] = result;
    return result;
  }

  bool loses(Position& pos, int n) {
    const auto key = std::make_pair(pos.key(), n);
    if (const auto it = loses_.find(key); it != loses_.end()) return it->second;
    ++nodes_;
    MoveList moves;
    pos.legal_moves(moves);
    bool result = true;
    if (moves.empty()) {
      result = pos.in_check();
    } else if (n == 0) {
      result = false;
    } else {
      for (const Move move : moves) {
        pos.make(move);
        const bool mated = wins(pos, n);
        pos.unmake();
        if (!mated) {
          result = false;
          break;
        }
      }
    }
    loses_[key] = result;
    return result;
  }

  // std::map rather than an unordered map: no hash function to choose, and the order is fixed.
  std::map<std::pair<std::uint64_t, int>, bool> wins_;
  std::map<std::pair<std::uint64_t, int>, bool> loses_;
  std::uint64_t nodes_ = 0;
};

}  // namespace engine::testing
