// Alpha-beta search with iterative deepening and quiescence. Single threaded and deterministic: the
// same position, history, depth or node limit, and contents of the transposition table give the
// same result.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/score.hpp"
#include "search/tt.hpp"

namespace engine {

struct SearchResult {
  // NO_MOVE only if there is no legal move.
  Move best_move = Move(Move::NO_MOVE);
  // Centipawns or a mate score (see score.hpp), from the side to move.
  int score = 0;
  // Last completed depth. 0 if none was completed; the move is then any legal move and the score
  // means nothing, unless there is no legal move, when the score is that of mate or stalemate.
  int depth = 0;
  // All nodes visited, those of an interrupted iteration and of searches that failed outside an
  // aspiration window included.
  std::uint64_t nodes = 0;
};

// Parts of the search that can be switched on one by one, so that each can be tested against the
// same search without it. A feature is on by default only after its match accepted it. UCI cannot
// switch them: these defaults are what the engine plays with (docs/decisions.md D-046).
struct SearchFeatures {
  // Principal variation search: every move after the first is searched with a zero window, and
  // again with the full one if that score lies strictly inside it. It usually saves nodes and never
  // changes the score of a search without a table.
  bool pvs = true;
  // Null move pruning: a node with a zero window that still scores at least beta after passing the
  // turn is cut off without searching a move. It can change scores. It acts on zero windows only,
  // so without PVS it does next to nothing.
  bool null_move = true;
  // Late move reductions: a quiet move that comes late in the move order is searched less deeply at
  // first, and again at the normal depth if that score beats alpha. It can change scores. Only the
  // zero-window searches of PVS are reduced, so without PVS it does nothing at all.
  bool lmr = true;
  // Aspiration windows: from depth 4 on, an iteration starts with a narrow window around the score
  // of the one before, and is searched again with a wider one if its score is not inside. It prunes
  // nothing by itself: without a table, null move pruning and late move reductions it changes only
  // node counts, never the score. It works with and without PVS.
  bool aspiration = true;
};

// The limits of one search, and the settings that are chosen per search: the evaluation and the
// features.
struct SearchLimits {
  // From 1 to kMaxDepth.
  int depth = kMaxDepth;
  // Never exceeded. The default is no limit in practice.
  std::uint64_t nodes = std::numeric_limits<std::uint64_t>::max();
  // If not null, the search ends soon after another thread sets it to true.
  const std::atomic<bool>* stop = nullptr;
  // The static evaluation at the leaves. Material only is kept as a baseline and for tests whose
  // expected scores were worked out from material values.
  Evaluator evaluator = Evaluator::kHce;
  SearchFeatures features;
  // If set, called after each completed iteration with the result so far; `nodes` is the count up
  // to that point. Interrupted iterations are not reported, and neither is a search that failed
  // outside its aspiration window, though its nodes are in the next count. It runs on the searching
  // thread, between iterations and outside the node loop, so it cannot change node counts. It must
  // not touch the position or the table, which the search is using.
  std::function<void(const SearchResult&)> on_iteration;
};

// `pos` is changed during the call and restored, history included, before it returns. The moves
// made on `pos` before the call count for threefold repetition.
//
// `tt` is read and filled, and nothing else outlives the call. Keeping it between the searches of a
// game saves work; clear it to make a result independent of earlier searches. A table of size 0
// switches it off, and with null move pruning and late move reductions off as well the score is
// exactly that of a plain negamax search.
SearchResult search(Position& pos, const SearchLimits& limits, TranspositionTable& tt);

}  // namespace engine
