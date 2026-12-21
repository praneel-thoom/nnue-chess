#include "search/search.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>

#include "eval/material.hpp"

namespace engine {
namespace {

// The only place that calls an evaluation.
int evaluate(const Position& pos) {
  const int score = evaluate_material(pos);
  // A larger value would be taken for a mate score.
  assert(std::abs(score) < kMate - kMaxPly);
  return score;
}

// The state of one call to search(). Nothing outlives the call, so equal calls give equal results.
class Searcher {
 public:
  Searcher(Position& pos, const SearchLimits& limits) : pos_(pos), limits_(limits) {}

  SearchResult run();

 private:
  int negamax(int alpha, int beta, int depth, int ply);
  int quiescence(int alpha, int beta, int ply);
  bool enter_node();
  bool is_drawn_by_repetition_or_material(int ply) const;

  Position& pos_;
  const SearchLimits& limits_;
  std::uint64_t nodes_ = 0;
  bool aborted_ = false;
  Move root_move_ = Move(Move::NO_MOVE);  // best move of the current iteration
};

SearchResult Searcher::run() {
  SearchResult result;
  MoveList moves;
  pos_.legal_moves(moves);
  if (moves.empty()) {
    // The game is over. Ply 0, so being mated here scores -kMate.
    result.score = pos_.in_check() ? -kMate : kDraw;
    return result;
  }
  // An interruption during the first iteration must still leave a legal move to return.
  result.best_move = moves[0];

  for (int depth = 1; depth <= limits_.depth; ++depth) {
    const int score = negamax(-kInfinity, kInfinity, depth, 0);
    // An interrupted iteration has seen only the first few root moves, in no useful order. Its
    // best move can be worse than the answer of the previous depth, so it is thrown away.
    if (aborted_) break;
    result.best_move = root_move_;
    result.score = score;
    result.depth = depth;
    // Every line of `depth` plies has been searched and nothing but alpha-beta cuts lines off, so
    // no shorter mate exists and going deeper cannot change the score. A longer mate, found by
    // quiescence, does not stop the search: there may be a shorter one between.
    if (kMate - std::abs(score) <= depth) break;
  }
  result.nodes = nodes_;
  return result;
}

// Counts the node, or returns false if a limit is reached. Every caller then returns a dummy value
// that nobody uses, after taking back its move. Unwinding by normal returns, rather than by an
// exception, is what restores the position.
bool Searcher::enter_node() {
  if (aborted_) return false;
  // Tested before counting, so that the count never exceeds the limit. Relaxed ordering is enough
  // because the flag carries no other data with it, and it costs no more than a plain load.
  if (nodes_ >= limits_.nodes ||
      (limits_.stop != nullptr && limits_.stop->load(std::memory_order_relaxed))) {
    aborted_ = true;
    return false;
  }
  ++nodes_;
  return true;
}

// These two need no move list, so they are tested before the moves are generated. A position that
// is mate cannot be drawn by either: the game would have ended the first time a mate position
// occurred, and insufficient material means that no mate is possible.
bool Searcher::is_drawn_by_repetition_or_material(int ply) const {
  return pos_.is_repetition(ply) || pos_.is_insufficient_material();
}

// Returns the score of the position from the side to move. Fail-soft: the best score found is
// returned even outside the window. It is exact inside (alpha, beta), an upper bound at or below
// alpha and a lower bound at or above beta.
int Searcher::negamax(int alpha, int beta, int depth, int ply) {
  // Before enter_node, since quiescence counts the node itself.
  if (depth == 0) return quiescence(alpha, beta, ply);
  if (!enter_node()) return 0;

  // The root is searched even if it is drawn by a rule, because the caller needs a move.
  const bool is_root = ply == 0;
  if (!is_root && is_drawn_by_repetition_or_material(ply)) return kDraw;

  MoveList moves;
  pos_.legal_moves(moves);
  if (moves.empty()) return pos_.in_check() ? -(kMate - ply) : kDraw;
  // Only after the mate test: checkmate on the hundredth ply wins the game.
  if (!is_root && pos_.halfmove_clock() >= 100) return kDraw;

  int best = -kInfinity;
  for (const Move move : moves) {
    pos_.make(move);
    // The opponent's score is the negative of ours, so the window is negated and its ends swap.
    const int score = -negamax(-beta, -alpha, depth - 1, ply + 1);
    pos_.unmake();
    // After unmake, so that the position is restored; before the score is used, since it means
    // nothing.
    if (aborted_) return 0;

    // Strictly greater keeps the first of equal moves. It is also needed for correctness: once
    // alpha is raised, a later move that scores no more than alpha returns only an upper bound,
    // which can equal the best score although the move is worse.
    if (score > best) {
      best = score;
      if (is_root) root_move_ = move;
    }
    alpha = std::max(alpha, best);
    // The opponent already has a better alternative earlier in the line and will not allow this
    // position, so its exact score does not matter.
    if (alpha >= beta) break;
  }
  return best;
}

// Searches on until the position is quiet, because a material count in the middle of an exchange
// is wrong by a piece.
//
// Stalemate is not detected. Only some of the moves are generated when not in check, and having
// none of those says nothing about having no legal move. A stalemating move at the last ply is
// therefore scored by material until the next iteration sees it in negamax.
int Searcher::quiescence(int alpha, int beta, int ply) {
  if (!enter_node()) return 0;
  if (is_drawn_by_repetition_or_material(ply)) return kDraw;
  // Captures and promotions run out, but each can be a check whose evasions are searched in full,
  // so the length of a line has no small bound. This also keeps mate scores in their range.
  if (ply >= kMaxPly) return evaluate(pos_);

  MoveList moves;
  int best = -kInfinity;
  if (pos_.in_check()) {
    // No stand pat: the threat to the king must be answered, so the material score is no lower
    // bound. All evasions are searched, since leaving out the quiet ones could report a false mate.
    pos_.legal_moves(moves);
    if (moves.empty()) return -(kMate - ply);
    if (pos_.halfmove_clock() >= 100) return kDraw;
  } else {
    // Not in check, so this cannot be mate and no moves are needed for this test.
    if (pos_.halfmove_clock() >= 100) return kDraw;
    // Stand pat: the side to move need not capture. Some quiet move is assumed to keep at least
    // the present material, which makes the evaluation a lower bound.
    best = evaluate(pos_);
    if (best >= beta) return best;
    alpha = std::max(alpha, best);
    pos_.legal_tactical_moves(moves);
  }

  // The same loop as in negamax, without a depth.
  for (const Move move : moves) {
    pos_.make(move);
    const int score = -quiescence(-beta, -alpha, ply + 1);
    pos_.unmake();
    if (aborted_) return 0;
    best = std::max(best, score);
    alpha = std::max(alpha, best);
    if (alpha >= beta) break;
  }
  return best;
}

}  // namespace

SearchResult search(Position& pos, const SearchLimits& limits) {
  assert(limits.depth >= 1 && limits.depth <= kMaxDepth);
  return Searcher(pos, limits).run();
}

}  // namespace engine
