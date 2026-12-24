#include "datagen/game.hpp"

#include <cstdlib>
#include <stdexcept>

#include "datagen/rng.hpp"
#include "search/score.hpp"
#include "search/search.hpp"

namespace engine::datagen {
namespace {

// Every search of a game goes through here. Clearing the table first makes a label a function of
// the game's moves and the limits alone (D-030): the checker can then repeat any search exactly,
// and the label does not depend on which positions the same table saw before.
SearchResult search_fresh(Position& pos, const GameSettings& settings, TranspositionTable& tt) {
  tt.clear();
  SearchLimits limits;
  limits.nodes = settings.nodes;
  limits.depth = settings.depth;
  limits.evaluator = settings.evaluator;
  // No stop flag: an interrupted search would change the label of the move.
  return search(pos, limits, tt);
}

// The fallback of search_label. No node limit: depth 1 is a finite tree (one ply of moves, then
// quiescence lines that end when captures and evasions run out, or at kMaxPly), so the search ends,
// while any node cap would bring back the same case at a higher threshold and need a second rule
// for it. Its cost is counted in the journal instead (D-032).
SearchResult search_depth_one(Position& pos, Evaluator evaluator, TranspositionTable& tt) {
  tt.clear();
  SearchLimits limits;
  limits.depth = 1;
  limits.evaluator = evaluator;
  return search(pos, limits, tt);
}

int from_white(const Position& pos, int score) {
  return pos.side_to_move() == Color::WHITE ? score : -score;
}

}  // namespace

LabelSearch search_label(Position& pos, const GameSettings& settings, TranspositionTable& tt) {
  const SearchResult label = search_fresh(pos, settings, tt);
  if (label.depth > 0) return LabelSearch{label, label.best_move, 0};
  const SearchResult fallback = search_depth_one(pos, settings.evaluator, tt);
  // With no node limit and no stop flag the first iteration always completes.
  if (fallback.depth < 1) throw std::logic_error("datagen: the depth-1 fallback completed nothing");
  return LabelSearch{label, fallback.best_move, fallback.nodes};
}

const char* to_string(Termination termination) {
  switch (termination) {
    case Termination::kCheckmate:
      return "checkmate";
    case Termination::kStalemate:
      return "stalemate";
    case Termination::kFiftyMoves:
      return "fifty-moves";
    case Termination::kRepetition:
      return "repetition";
    case Termination::kInsufficientMaterial:
      return "insufficient-material";
    case Termination::kWinAdjudication:
      return "win-adjudication";
    case Termination::kMoveCap:
      break;
  }
  return "move-cap";
}

const char* to_string(GameStatus status) {
  switch (status) {
    case GameStatus::kFinished:
      return "finished";
    case GameStatus::kMoveCap:
      return "move-cap";
    case GameStatus::kOpeningRejected:
      break;
  }
  return "opening-rejected";
}

void WinAdjudicator::add(int score_white) {
  if (settings_.plies == 0) return;
  // valid() requires a positive bound when the rule is on, so at most one of these holds.
  const bool white = score_white >= settings_.score;
  const bool black = score_white <= -settings_.score;
  if (!white && !black) {
    streak_ = 0;
  } else if (streak_ > 0 && white_ahead_ == white) {
    ++streak_;
  } else {
    streak_ = 1;
    white_ahead_ = white;
  }
}

std::optional<Result> WinAdjudicator::verdict() const {
  if (settings_.plies == 0 || streak_ < settings_.plies) return std::nullopt;
  return white_ahead_ ? Result::kWhiteWins : Result::kBlackWins;
}

std::optional<Ending> game_end(const Position& pos, std::optional<Result> win, int max_fullmove) {
  MoveList moves;
  pos.legal_moves(moves);
  if (moves.empty()) {
    if (!pos.in_check()) return Ending{Termination::kStalemate, Result::kDraw};
    const Result winner =
        pos.side_to_move() == Color::WHITE ? Result::kBlackWins : Result::kWhiteWins;
    return Ending{Termination::kCheckmate, winner};
  }
  // After the mate test: checkmate on the hundredth ply wins (D-015).
  if (pos.halfmove_clock() >= 100) return Ending{Termination::kFiftyMoves, Result::kDraw};
  if (pos.is_repetition(0)) return Ending{Termination::kRepetition, Result::kDraw};
  if (pos.is_insufficient_material()) {
    return Ending{Termination::kInsufficientMaterial, Result::kDraw};
  }
  if (win.has_value()) return Ending{Termination::kWinAdjudication, *win};
  if (static_cast<int>(pos.raw().fullMoveNumber()) > max_fullmove) {
    return Ending{Termination::kMoveCap, Result::kDraw};
  }
  return std::nullopt;
}

bool GameSettings::valid() const {
  // The cap is below 255 full moves (D-030). Every searched position has a fullmove number of at
  // most max_fullmove, so it always fits the record's fullmove byte (1 to 255, format.hpp) and the
  // stored number is exact.
  const bool cap_ok = max_fullmove >= 1 && max_fullmove <= kMaxFullmoveCap;
  // A bound of 0 with the rule on would count every score of 0 as a win for both sides.
  const bool win_ok = win.plies >= 0 && (win.plies == 0 || win.score > 0);
  return nodes >= 1 && depth >= 1 && depth <= kMaxDepth && random_plies >= 0 &&
         balance_bound >= 0 && opening_attempts >= 1 && cap_ok && win_ok &&
         filter.min_ply >= random_plies;
}

GameRecord play_game(std::uint64_t run_seed, std::uint64_t index, const GameSettings& settings,
                     TranspositionTable& tt) {
  GameRecord game;
  game.index = index;
  game.seed = game_seed(run_seed, index);
  // One stream per game, used only for the opening, so its draws depend on nothing outside the
  // game. Redrawn openings continue the same stream.
  SplitMix64 rng(game.seed);

  Position pos = Position::startpos();
  std::optional<SearchResult> balance;
  for (int attempt = 1; attempt <= settings.opening_attempts && !balance; ++attempt) {
    game.opening_attempts = attempt;
    game.opening_score.reset();
    game.plies.clear();
    pos = Position::startpos();
    bool ended = false;
    for (int i = 0; i < settings.random_plies && !ended; ++i) {
      ended = game_end(pos, std::nullopt, settings.max_fullmove).has_value();
      if (ended) break;
      MoveList moves;
      pos.legal_moves(moves);
      const auto pick = uniform_below(rng, static_cast<std::uint32_t>(moves.size()));
      const Move move = moves[static_cast<int>(pick)];
      game.plies.push_back(Ply{move, true, 0, 0, 0, Verdict::kEarlyPly, 0});
      pos.make(move);
    }
    // An opening in which the game is already over is drawn again, like an unbalanced one.
    if (ended || game_end(pos, std::nullopt, settings.max_fullmove).has_value()) continue;
    const SearchResult found = search_fresh(pos, settings, tt);
    game.opening_score = found.score;
    // With no completed iteration the score is a meaningless 0, so the opening's balance is
    // unknown: it counts as not balanced.
    if (found.depth > 0 && std::abs(found.score) <= settings.balance_bound) balance = found;
  }
  if (!balance) {
    game.status = GameStatus::kOpeningRejected;
    game.plies.clear();
    return game;
  }

  // The balance search ran on the first position of the game proper, with a cleared table and the
  // label limits, so it is exactly the search that position would get: it is used as its label.
  std::optional<SearchResult> pending = balance;
  WinAdjudicator win(settings.win);
  for (int ply = settings.random_plies;; ++ply) {
    const std::optional<Result> verdict = win.verdict();
    const std::optional<Ending> enforced = game_end(pos, verdict, settings.max_fullmove);
    if (!settings.win.enforce && !game.win_audit && enforced &&
        enforced->termination == Termination::kWinAdjudication) {
      game.win_audit = WinAudit{ply, *verdict};
    }
    const std::optional<Ending> end =
        settings.win.enforce ? enforced : game_end(pos, std::nullopt, settings.max_fullmove);
    if (end) {
      game.ending = end;
      game.status =
          end->termination == Termination::kMoveCap ? GameStatus::kMoveCap : GameStatus::kFinished;
      return game;
    }
    // game_end found a legal move, so search_label returns one. The balance search completed an
    // iteration (an opening without one is drawn again), so it needs no fallback.
    const LabelSearch searched =
        pending ? LabelSearch{*pending, pending->best_move, 0} : search_label(pos, settings, tt);
    pending.reset();
    const SearchResult& found = searched.label;
    game.plies.push_back(Ply{searched.move, false, found.score, found.depth, found.nodes,
                             classify(pos, ply, found, settings.filter), searched.fallback_nodes});
    // The label's score, so adjudication depends only on searches at the run's limits; a label
    // without depth scores 0 and ends any run of large scores.
    win.add(from_white(pos, found.score));
    pos.make(searched.move);
  }
}

}  // namespace engine::datagen
