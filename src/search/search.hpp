// Alpha-beta search with iterative deepening and quiescence. Single threaded and deterministic: the
// same position, history and depth or node limit give the same result.
#pragma once

#include <atomic>
#include <cstdint>
#include <limits>

#include "board/position.hpp"
#include "search/score.hpp"

namespace engine {

struct SearchLimits {
  // From 1 to kMaxDepth.
  int depth = kMaxDepth;
  // Never exceeded. The default is no limit in practice.
  std::uint64_t nodes = std::numeric_limits<std::uint64_t>::max();
  // If not null, the search ends soon after another thread sets it to true.
  const std::atomic<bool>* stop = nullptr;
};

struct SearchResult {
  // NO_MOVE only if there is no legal move.
  Move best_move = Move(Move::NO_MOVE);
  // Centipawns or a mate score (see score.hpp), from the side to move.
  int score = 0;
  // Last completed depth. 0 if none was completed; the move is then any legal move and the score
  // means nothing, unless there is no legal move, when the score is that of mate or stalemate.
  int depth = 0;
  // All nodes visited, those of an interrupted iteration included.
  std::uint64_t nodes = 0;
};

// `pos` is changed during the call and restored, history included, before it returns. The moves
// made on `pos` before the call count for threefold repetition.
SearchResult search(Position& pos, const SearchLimits& limits);

}  // namespace engine
