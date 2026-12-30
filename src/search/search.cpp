#include "search/search.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <optional>

#include "eval/evaluate.hpp"
#include "search/move_order.hpp"

namespace engine {
namespace {

// Null move pruning searches the position after a pass this much shallower than the node: one ply
// for the pass and R = 2 more. The node must be at least this deep, so that the depth stays at or
// above 0. Fixed before the match and not tuned against it (docs/decisions.md D-040).
constexpr int kNullMoveDepthCost = 3;

// Late move reductions. The first moves of a node are the likeliest to be best, so moves at an
// index (from 0) below kLmrMinIndex keep the normal depth. With a node depth of at least
// kLmrMinDepth, a move reduced by one ply is still searched to depth 1 or more, so no reduction
// drops into quiescence, which does not detect stalemate and sees quiet moves only in check. Later
// moves in deeper nodes lose two plies. All fixed before the match and not tuned against it
// (docs/decisions.md D-042).
constexpr int kLmrMinDepth = 3;
constexpr int kLmrMinIndex = 3;
constexpr int kLmrTwoPlyMinDepth = 6;
constexpr int kLmrTwoPlyMinIndex = 6;

// Aspiration windows. The first iterations are cheap and their scores still move a lot, so only
// those from kAspirationMinDepth on start with a window: the score of the iteration before, plus
// and minus the first distance in centipawns. A side that fails moves on to the next distance, and
// after the last one to infinity. All fixed before the match and not tuned against it
// (docs/decisions.md D-044).
constexpr int kAspirationMinDepth = 4;
constexpr std::array<int, 2> kAspirationDistances = {30, 120};

// The state of one call to search(). Only the table outlives the call, so equal calls with equal
// tables give equal results.
class Searcher {
 public:
  Searcher(Position& pos, const SearchLimits& limits, TranspositionTable& tt)
      : pos_(pos), limits_(limits), tt_(tt) {}

  SearchResult run();

 private:
  int evaluate() const;
  int search_root(int depth, int previous_score);
  int negamax(int alpha, int beta, int depth, int ply, bool null_allowed);
  bool may_try_null_move(int alpha, int beta, int depth, int ply) const;
  int quiescence(int alpha, int beta, int ply);
  bool enter_node();
  bool is_drawn_by_repetition_or_material(int ply) const;
  bool is_independent_of_history(int score, int depth, int ply) const;

  Position& pos_;
  const SearchLimits& limits_;
  TranspositionTable& tt_;
  std::uint64_t nodes_ = 0;
  bool aborted_ = false;
  // Best move of the current search of the root, and the first one to be tried in the next. Until
  // the first root move is searched, it is still that of the search before: the best move of the
  // previous iteration, or the move that failed high in this one, or NO_MOVE at the very start.
  Move root_move_ = Move(Move::NO_MOVE);
  // One pair for each ply of the main search. They start empty at every call, as does the history,
  // so that a result does not depend on earlier searches.
  std::array<Killers, kMaxPly> killers_;
  History history_;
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
    const int score = search_root(depth, result.score);
    // An interrupted iteration is thrown away, which makes the answer exactly that of the last
    // completed depth: its move, its score and its depth. That includes a repeated search: a move
    // that has already failed high is not returned, although it is probably better, and after a
    // fail low the previous move is, although its score is known to have dropped (D-044). Using
    // the move that failed high, or the best move so far of a search in which the previous one went
    // first and gave an exact score, might be a gain, but it has to be measured (D-018).
    if (aborted_) break;
    result.best_move = root_move_;
    result.score = score;
    result.depth = depth;
    // Before the mate test below, so that the depth that ends the search is reported too.
    if (limits_.on_iteration) {
      SearchResult so_far = result;
      so_far.nodes = nodes_;
      limits_.on_iteration(so_far);
    }
    // Without null move pruning and late move reductions every line of `depth` plies has been
    // searched: only alpha-beta cuts lines off, and a table entry replaces a search only if it is
    // at least as deep. So no shorter mate exists and going deeper cannot change the score, apart
    // from the path dependence that remains in table scores (see is_independent_of_history). A
    // longer mate, found by quiescence or a deeper entry, does not stop the search: there may be a
    // shorter one between.
    //
    // With null move pruning a pass may have cut off the line of a shorter mate, and late move
    // reductions may have searched one of its quiet moves too shallowly to see it. The mate found
    // is real but need not be the shortest, and since the search stops here a shorter one is then
    // never found. The rule stays: the game is won or lost either way.
    if (kMate - std::abs(score) <= depth) break;
  }
  result.nodes = nodes_;
  return result;
}

// Searches the root to `depth` until the score is exact, and returns it. The score of the previous
// iteration is the best guess, and a narrow window around it cuts off more than the full one. If
// the score is not inside, it is only a bound, and the root is searched again with that side
// widened.
//
// A side is widened once for each distance at most, the last time to infinity, where nothing can
// fail. So there are at most five searches: two that fail low, two that fail high, and one that
// succeeds. Both sides can fail in one iteration, because the table, null move pruning and late
// move reductions let a score depend on the window; each side therefore keeps its own count.
//
// All of these searches count their nodes. Killers, history and table entries of a failed one stay,
// which is part of what makes the next one cheaper.
int Searcher::search_root(int depth, int previous_score) {
  // A mate score says nothing about how far the next score can be from it.
  if (!limits_.features.aspiration || depth < kAspirationMinDepth ||
      is_mate_score(previous_score)) {
    return negamax(-kInfinity, kInfinity, depth, 0, false);
  }
  const Move previous_move = root_move_;
  // How often each side has failed. At the end of the distances it is open.
  std::size_t failed_low = 0;
  std::size_t failed_high = 0;
  while (true) {
    const int alpha = failed_low < kAspirationDistances.size()
                          ? previous_score - kAspirationDistances[failed_low]
                          : -kInfinity;
    const int beta = failed_high < kAspirationDistances.size()
                         ? previous_score + kAspirationDistances[failed_high]
                         : kInfinity;
    const int score = negamax(alpha, beta, depth, 0, false);
    // Before the score is used: the dummy one of an interrupted search means nothing.
    if (aborted_) return score;
    // Equal to a bound is a failure too: at alpha the score is only an upper bound, and another
    // move may be the best one; at beta it is only a lower bound.
    if (score > alpha && score < beta) return score;
    if (score <= alpha) {
      ++failed_low;
      // Every move got only an upper bound, and the highest of those does not tell which move is
      // best, so the best move of the previous iteration goes first again. This is for the move
      // order only: the next search sets root_move_ at its first move, and an interrupted one does
      // not read it. After a fail high it stays the move that failed high, the likeliest best one.
      root_move_ = previous_move;
    } else {
      ++failed_high;
    }
    // Between an ordinary score and a mate there is no distance that a small step could cover.
    if (is_mate_score(score)) failed_low = failed_high = kAspirationDistances.size();
  }
}

// The only place that calls an evaluation, the one chosen in the limits.
int Searcher::evaluate() const {
  const int score = engine::evaluate(pos_, limits_.evaluator);
  // A larger value would be taken for a mate score.
  assert(std::abs(score) < kMate - kMaxPly);
  return score;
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

// The key of a position contains neither the game history nor the halfmove clock, but draws depend
// on both. This tells whether a score of the current position, of the given depth and with mates
// counted from the root, may pass between searches that differ in them. It is asked before a score
// is stored and before a stored one is used.
//
// Rule A, repetition: a position that has occurred before is one occurrence nearer to a draw than
// elsewhere, so its value here is its own. Without this rule the entry of the root would answer
// when a line returns to the root, and a perpetual check would never be seen.
//
// Rule B, 50 moves: the clock must stay clear of 100 within the reach of the score, which is its
// depth, or the distance of its mate if that is longer. When storing, this keeps such draws out of
// the table. When reading, it keeps a score from hiding one. Quiescence goes beyond the depth, but
// only evasions advance the clock there, and the margin of 10 plies is for them.
//
// Two errors remain. A score can include a draw by repetition of a position earlier on the path
// that led to it, although another path has no such draw, or has others. And an entry can rest on
// deeper entries, so that its true reach exceeds its depth and it overlooks a 50-move draw.
// Avoiding them would mean giving up most of the table.
bool Searcher::is_independent_of_history(int score, int depth, int ply) const {
  constexpr int kSafeClock = 90;
  const int reach = is_mate_score(score) ? std::max(depth, kMate - std::abs(score) - ply) : depth;
  return pos_.halfmove_clock() + reach < kSafeClock && !pos_.occurred_before();
}

// Null move pruning rests on the idea that some move is at least as good as passing. The window,
// depth and evaluation are tested to try it only where it can apply and is likely to succeed; the
// other conditions keep it sound, or nearly so.
bool Searcher::may_try_null_move(int alpha, int beta, int depth, int ply) const {
  if (!limits_.features.null_move) return false;
  // The root must return a move that was searched. A zero window means that the node is only asked
  // whether it reaches beta; a node with an open window has to give an exact score.
  if (ply == 0 || beta - alpha != 1 || depth < kNullMoveDepthCost) return false;
  // In check, passing would leave the king to be captured. What a pass shows about a mate distance
  // is nothing, whichever side mates.
  if (pos_.in_check() || is_mate_score(beta)) return false;
  // Zugzwang, where every move is worse than passing, is common when only the king and pawns can
  // move. With a piece it is rare but possible, and is then misjudged (D-040).
  if (!pos_.raw().hasNonPawnMaterial(pos_.side_to_move())) return false;
  // Last, because it costs the most.
  return evaluate() >= beta;
}

// Returns the score of the position from the side to move. Fail-soft: the best score found is
// returned even outside the window. It is exact inside (alpha, beta), an upper bound at or below
// alpha and a lower bound at or above beta. With null move pruning or late move reductions the
// bounds are not proven.
//
// `null_allowed` is false right after a pass: two in a row would only repeat the node at a lower
// depth. The evaluation has no bonus for the side to move, so after a pass it is the exact negative
// and may_try_null_move would refuse anyway; this does not rely on that.
int Searcher::negamax(int alpha, int beta, int depth, int ply, bool null_allowed) {
  // Before enter_node, since quiescence counts the node itself.
  if (depth == 0) return quiescence(alpha, beta, ply);
  if (!enter_node()) return 0;

  // The root is searched even if it is drawn by a rule, because the caller needs a move.
  const bool is_root = ply == 0;
  if (!is_root && is_drawn_by_repetition_or_material(ply)) return kDraw;

  // Only now, since the entry knows nothing of a draw by repetition. The root is never cut off,
  // because the caller needs a move that has been searched; its entry still gives a first move.
  const std::uint64_t key = pos_.key();
  const std::optional<TTHit> hit = tt_.probe(key, ply);
  if (!is_root && hit.has_value() && hit->depth >= depth) {
    const bool fits = hit->bound == Bound::kExact ||
                      (hit->bound == Bound::kLower && hit->score >= beta) ||
                      (hit->bound == Bound::kUpper && hit->score <= alpha);
    if (fits && is_independent_of_history(hit->score, hit->depth, ply)) return hit->score;
  }

  MoveList moves;
  pos_.legal_moves(moves);
  if (moves.empty()) return pos_.in_check() ? -(kMate - ply) : kDraw;
  // Only after the mate test: checkmate on the hundredth ply wins the game.
  if (!is_root && pos_.halfmove_clock() >= 100) return kDraw;

  if (null_allowed && may_try_null_move(alpha, beta, depth, ply)) {
    // The pass clears the en passant square and leaves the halfmove clock as it is; unmake_null
    // restores both. It counts as a ply, for mate distances and because the position keeps it in
    // its history: is_repetition(ply) would otherwise misplace the root.
    pos_.make_null();
    const int score = -negamax(-beta, -beta + 1, depth - kNullMoveDepthCost, ply + 1, false);
    pos_.unmake_null();
    // As in the move loop: after unmake, before the score is used.
    if (aborted_) return 0;
    // Not stored in the table, since no move was found and the depth searched is lower.
    //
    // The value returned is never a mate score. A mate found after a pass is not proven for this
    // node: it needs the free move, or a move that is no worse than passing. Its distance would
    // also reach the parent's table entry as if it were exact. So only beta is claimed, which is
    // not a mate score (may_try_null_move). A score of being mated cannot get here, as it lies
    // below any such beta.
    if (score >= beta) return is_mate_score(score) ? beta : score;
  }

  // The best move of an earlier search of this position goes first. It is most likely still the
  // best one, and a high alpha from the start cuts off more in the other moves. At the root the
  // previous iteration gives it, or the search of this one that failed high (see search_root),
  // which also works without a table; the first iteration has none.
  //
  // A move from the table is never made as such. It only raises the rank of an equal move in the
  // list of legal moves, so a move that is illegal here, after a key collision, does nothing.
  Move first = hit.has_value() ? hit->move : Move(Move::NO_MOVE);
  if (is_root && root_move_ != Move(Move::NO_MOVE)) first = root_move_;
  Killers& killers = killers_[static_cast<std::size_t>(ply)];
  score_moves(pos_, moves, first, killers, history_);

  // Late move reductions, the conditions that hold for the whole node. Every root move keeps its
  // full depth, since the root's choice is the answer. In check the moves are few and forced, so
  // being late in the order says little. Only a scout is reduced, because its result is a yes or
  // no that a second search can check; so without PVS nothing is. Asked before the loop, while the
  // position is still that of the node.
  const bool reduces_late_moves = limits_.features.lmr && limits_.features.pvs && !is_root &&
                                  depth >= kLmrMinDepth && !pos_.in_check();

  const int original_alpha = alpha;
  int best = -kInfinity;
  Move best_move = Move(Move::NO_MOVE);
  for (int i = 0; i < moves.size(); ++i) {
    const Move move = pick_move(moves, i);
    // PVS: with good move order the first move is usually the best, so the others only have to be
    // shown to be no better. The zero window (alpha, alpha + 1) asks just that, and cuts off more
    // than the full one. Scores are integers, so no score lies strictly inside it. The first move
    // has no alpha worth testing against. In a node whose own window is already zero, the two
    // windows are the same.
    const bool scout = limits_.features.pvs && i > 0;
    // Captures and promotions change the balance at once, and a killer refuted a neighbouring
    // position, so neither is reduced. Before make: is_quiet reads the position before the move.
    const bool late_quiet = reduces_late_moves && i >= kLmrMinIndex && move != killers.first() &&
                            move != killers.second() && is_quiet(pos_, move);
    pos_.make(move);
    // After make, being in check means that the move gives check. Such a move keeps its depth,
    // since it forces the reply and can decide the game at once.
    int reduction = 0;
    if (late_quiet && !pos_.in_check()) {
      reduction = depth >= kLmrTwoPlyMinDepth && i >= kLmrTwoPlyMinIndex ? 2 : 1;
    }
    // The opponent's score is the negative of ours, so the window is negated and its ends swap.
    // At i > 0 alpha is at least the score of a move, above -kInfinity, so alpha + 1 is in range.
    int score = -negamax(scout ? -alpha - 1 : -beta, -alpha, depth - 1 - reduction, ply + 1, true);
    // A reduced move that seems to beat alpha is asked again at the normal depth, still with the
    // zero window. At or below alpha the reduced score is accepted as a refutation although it is
    // shallower than the node asks for; that is where the nodes are saved, and the risk.
    if (reduction > 0 && !aborted_ && score > alpha) {
      score = -negamax(-alpha - 1, -alpha, depth - 1, ply + 1, true);
    }
    // Strictly inside the full window the scout gave only a lower bound, and the move may be the
    // new best one, so its exact score is needed. At or above beta the bound is enough for the
    // cutoff below, and at or below alpha the move is refuted. The dummy score of an interrupted
    // scout is not looked at; a second search would only return at once.
    if (scout && !aborted_ && score > alpha && score < beta) {
      score = -negamax(-beta, -alpha, depth - 1, ply + 1, true);
    }
    pos_.unmake();
    // After unmake, so that the position is restored; before the score is used or stored, since it
    // means nothing. It covers all searches of the move, up to three, so best, alpha and root_move_
    // below only ever see the last one: never a scout that was about to be searched again, and
    // never a reduced score above alpha.
    if (aborted_) return 0;

    // Strictly greater keeps the first of equal moves. It is also needed for correctness: once
    // alpha is raised, a later move that scores no more than alpha returns only an upper bound,
    // which can equal the best score although the move is worse.
    if (score > best) {
      best = score;
      best_move = move;
      if (is_root) root_move_ = move;
    }
    alpha = std::max(alpha, best);
    // The opponent already has a better alternative earlier in the line and will not allow this
    // position, so its exact score does not matter.
    if (alpha >= beta) {
      // Captures are ordered well by their value alone, so only quiet moves are remembered.
      if (is_quiet(pos_, move)) {
        killers.add(move);
        history_.add_cutoff(pos_.side_to_move(), move, depth);
      }
      break;
    }
  }

  if (is_independent_of_history(best, depth, ply)) {
    // Compared with alpha as it was at entry: after a move has raised alpha, the best score equals
    // it and is exact.
    const Bound bound = best >= beta             ? Bound::kLower
                        : best <= original_alpha ? Bound::kUpper
                                                 : Bound::kExact;
    // With an upper bound every score is only an upper bound, and the highest of those does not
    // tell which move is best.
    if (bound == Bound::kUpper) best_move = Move(Move::NO_MOVE);
    tt_.store(key, ply, depth, best, bound, best_move);
  }
  return best;
}

// Searches on until the position is quiet, because a static evaluation in the middle of an exchange
// is wrong by a piece. The table is neither read nor filled here (D-018).
//
// Stalemate is not detected. Only some of the moves are generated when not in check, and having
// none of those says nothing about having no legal move. A stalemating move at the last ply is
// therefore scored by the evaluation until the next iteration sees it in negamax.
int Searcher::quiescence(int alpha, int beta, int ply) {
  if (!enter_node()) return 0;
  if (is_drawn_by_repetition_or_material(ply)) return kDraw;
  // Captures and promotions run out, but each can be a check whose evasions are searched in full,
  // so the length of a line has no small bound. This also keeps mate scores in their range.
  if (ply >= kMaxPly) return evaluate();

  MoveList moves;
  int best = -kInfinity;
  if (pos_.in_check()) {
    // No stand pat: the threat to the king must be answered, so the static evaluation is no lower
    // bound. All evasions are searched, since leaving out the quiet ones could report a false mate.
    pos_.legal_moves(moves);
    if (moves.empty()) return -(kMate - ply);
    if (pos_.halfmove_clock() >= 100) return kDraw;
  } else {
    // Not in check, so this cannot be mate and no moves are needed for this test.
    if (pos_.halfmove_clock() >= 100) return kDraw;
    // Stand pat: the side to move need not capture. Some quiet move is assumed to keep at least
    // the present evaluation, which makes it a lower bound.
    best = evaluate();
    if (best >= beta) return best;
    alpha = std::max(alpha, best);
    pos_.legal_tactical_moves(moves);
  }

  // The same ranks as in the main search. Killers are kept per ply of the main search only, so
  // there are none here. When in check, quiet evasions follow the captures, by history.
  score_moves(pos_, moves, Move(Move::NO_MOVE), Killers(), history_);

  // The same loop as in negamax, without a depth.
  for (int i = 0; i < moves.size(); ++i) {
    const Move move = pick_move(moves, i);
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

SearchResult search(Position& pos, const SearchLimits& limits, TranspositionTable& tt) {
  assert(limits.depth >= 1 && limits.depth <= kMaxDepth);
  // Here rather than in the caller, who could forget it.
  tt.new_search();
  return Searcher(pos, limits, tt).run();
}

}  // namespace engine
