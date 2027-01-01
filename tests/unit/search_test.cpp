// Search results in positions whose value is known, and agreement with a plain negamax.
#include "search/search.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/move_order.hpp"
#include "search/score.hpp"
#include "search/tt.hpp"

namespace engine {
namespace {

// No default for the evaluator: the search defaults to the HCE, and every row must say which one
// its expected value was worked out for.
SearchLimits depth_limit(int depth, Evaluator evaluator,
                         SearchFeatures features = {
                             .pvs = false, .null_move = false, .lmr = false, .aspiration = false}) {
  SearchLimits limits;
  limits.depth = depth;
  limits.evaluator = evaluator;
  limits.features = features;
  return limits;
}

// Rows whose expected value follows from the rules alone (mate, stalemate, the draw rules) run
// under both. Rows whose value was worked out by hand from material values run under material only.
constexpr Evaluator kBothEvaluators[] = {Evaluator::kMaterial, Evaluator::kHce};

std::string evaluator_name(Evaluator evaluator) {
  return evaluator == Evaluator::kHce ? "HCE" : "material";
}

Position parse(const char* fen, const std::vector<const char*>& history = {}) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  if (!pos.has_value()) return Position::startpos();
  for (const char* text : history) {
    const std::optional<Move> move = pos->parse_uci(text);
    EXPECT_TRUE(move.has_value()) << text;
    if (!move.has_value()) break;
    pos->make(*move);
  }
  return *pos;
}

// The feature sets that only skip work and must give the score of a plain full-width search. Off is
// written out, here and in depth_limit, so that a new default cannot switch it on unnoticed.
struct FeatureSet {
  const char* name;
  SearchFeatures features;
};
constexpr FeatureSet kExactFeatureSets[] = {
    {"no features", {.pvs = false, .null_move = false, .lmr = false, .aspiration = false}},
    {"PVS", {.pvs = true, .null_move = false, .lmr = false, .aspiration = false}},
    {"aspiration", {.pvs = false, .null_move = false, .lmr = false, .aspiration = true}},
    {"PVS and aspiration", {.pvs = true, .null_move = false, .lmr = false, .aspiration = true}}};

// Null move pruning and late move reductions may change scores, so they are not among the sets
// above.
constexpr SearchFeatures kNullMoveOff = {
    .pvs = true, .null_move = false, .lmr = false, .aspiration = false};
constexpr SearchFeatures kNullMoveOn = {
    .pvs = true, .null_move = true, .lmr = false, .aspiration = false};
constexpr SearchFeatures kLmrOff = {
    .pvs = true, .null_move = false, .lmr = false, .aspiration = false};
constexpr SearchFeatures kLmrOn = {
    .pvs = true, .null_move = false, .lmr = true, .aspiration = false};
constexpr SearchFeatures kNullMoveAndLmrOn = {
    .pvs = true, .null_move = true, .lmr = true, .aspiration = false};
constexpr SearchFeatures kEverythingOn = {
    .pvs = true, .null_move = true, .lmr = true, .aspiration = true};

// Table sizes in MiB: switched off, and the smallest.
constexpr std::size_t kTableSizes[] = {0, 1};

std::string table_name(std::size_t size) {
  return size == 0 ? "table off" : "cleared table";
}

// Exact rows. The expected values were worked out by hand from the rules, not taken from the
// engine.

struct ExactCase {
  const char* why;
  const char* fen;
  // Played before the search, so that they belong to the game history.
  std::vector<const char*> history;
  int depth;
  // nullptr if several moves are equally good.
  const char* move;
  int score;
};

void run_exact(const ExactCase& c, Evaluator evaluator) {
  SCOPED_TRACE(std::string(c.why) + ": " + c.fen + ", " + evaluator_name(evaluator));
  Position pos = parse(c.fen, c.history);
  for (const FeatureSet& set : kExactFeatureSets) {
    SCOPED_TRACE(set.name);
    for (const std::size_t size : kTableSizes) {
      SCOPED_TRACE(table_name(size));
      TranspositionTable tt(size);
      const SearchResult result = search(pos, depth_limit(c.depth, evaluator, set.features), tt);
      EXPECT_EQ(result.score, c.score);
      ASSERT_NE(result.best_move, Move(Move::NO_MOVE));
      const std::string best = Position::to_uci(result.best_move);
      EXPECT_TRUE(pos.parse_uci(best).has_value()) << best << " is not legal";
      if (c.move != nullptr) {
        EXPECT_EQ(best, c.move);
      }
    }
  }
}

void run_exact_both(const ExactCase& c) {
  for (const Evaluator evaluator : kBothEvaluators) run_exact(c, evaluator);
}

void run_exact_material(const ExactCase& c) {
  run_exact(c, Evaluator::kMaterial);
}

TEST(SearchExact, Mates) {
  constexpr const char* kBackRank = "6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1";
  constexpr const char* kBackRankClock99 = "6k1/5ppp/8/8/8/8/8/K3R3 w - - 99 80";
  const std::vector<ExactCase> cases = {
      {"back rank mate", kBackRank, {}, 1, "e1e8", kMate - 1},
      {"mate goes before the 50-move rule", kBackRankClock99, {}, 1, "e1e8", kMate - 1},
      {"mate in two", "7k/8/8/8/8/8/R7/1R2K3 w - - 0 1", {}, 3, nullptr, kMate - 3},
      {"mate in two, black", "1r2k3/r7/8/8/8/8/8/7K b - - 0 1", {}, 3, nullptr, kMate - 3},
      {"mated in one", "7k/R7/8/8/8/8/8/1R2K3 b - - 0 1", {}, 2, "h8g8", -(kMate - 2)},
  };
  for (const ExactCase& c : cases) run_exact_both(c);
}

// Quiescence finds this mate already at depth 1: Re8+ forces Nf8, and Rxf8 is mate because the
// bishop guards f8. The search must still go on to depth 3, where all lines of that length have
// been seen, and must stop there although the limit is higher.
TEST(SearchExact, StopsOnceNoShorterMateIsPossible) {
  auto pos = Position::from_fen("6k1/5ppp/6n1/8/1B6/8/8/K3R3 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const FeatureSet& set : kExactFeatureSets) {
      SCOPED_TRACE(set.name);
      for (const std::size_t size : kTableSizes) {
        SCOPED_TRACE(table_name(size));
        TranspositionTable tt(size);
        const SearchResult first = search(*pos, depth_limit(1, evaluator, set.features), tt);
        EXPECT_EQ(first.score, kMate - 3);
        EXPECT_EQ(first.depth, 1);
        tt.clear();
        const SearchResult last = search(*pos, depth_limit(5, evaluator, set.features), tt);
        EXPECT_EQ(last.score, kMate - 3);
        EXPECT_EQ(Position::to_uci(last.best_move), "e1e8");
        EXPECT_EQ(last.depth, 3);
      }
    }
  }
}

// The same rule for the side that is being mated, whose score is negative.
TEST(SearchExact, StopsOnceTheLossIsCertain) {
  auto pos = Position::from_fen("7k/R7/8/8/8/8/8/1R2K3 b - - 0 1");
  ASSERT_TRUE(pos.has_value());
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const FeatureSet& set : kExactFeatureSets) {
      SCOPED_TRACE(set.name);
      for (const std::size_t size : kTableSizes) {
        SCOPED_TRACE(table_name(size));
        TranspositionTable tt(size);
        const SearchResult result = search(*pos, depth_limit(5, evaluator, set.features), tt);
        EXPECT_EQ(result.score, -(kMate - 2));
        EXPECT_EQ(result.depth, 2);
      }
    }
  }
}

TEST(SearchExact, NoLegalMoveAtTheRoot) {
  auto mated = Position::from_fen("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1");
  ASSERT_TRUE(mated.has_value());
  auto stalemated = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
  ASSERT_TRUE(stalemated.has_value());
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const std::size_t size : kTableSizes) {
      SCOPED_TRACE(table_name(size));
      TranspositionTable tt(size);
      const SearchResult lost = search(*mated, depth_limit(3, evaluator), tt);
      EXPECT_EQ(lost.best_move, Move(Move::NO_MOVE));
      EXPECT_EQ(lost.score, -kMate);
      const SearchResult drawn = search(*stalemated, depth_limit(3, evaluator), tt);
      EXPECT_EQ(drawn.best_move, Move(Move::NO_MOVE));
      EXPECT_EQ(drawn.score, kDraw);
    }
  }
}

// Quiescence does not look for stalemate, so at depth 1 protecting the pawn still seems to keep
// it. At depth 2 the main search sees that the move is stalemate. The value 100 is the material
// count; at depth 2 every move is stalemate or lets Kxa7 reach bare kings, whatever the evaluation.
TEST(SearchExact, Stalemate) {
  constexpr const char* kFen = "k7/P7/2K5/8/8/8/8/8 w - - 0 1";
  run_exact_material({"stalemate at the horizon", kFen, {}, 1, "c6b6", 100});
  run_exact_both({"stalemate in the main search", kFen, {}, 2, nullptr, kDraw});
}

TEST(SearchExact, FiftyMoveRule) {
  constexpr const char* kFen = "4k3/8/8/8/8/8/8/K2R4 w - - 99 80";
  run_exact_both({"every move reaches clock 100", kFen, {}, 1, nullptr, kDraw});

  // The only legal move is Bf1, which gives check at clock 100. Black could answer Rxf1 mate, but
  // the game is already drawn. Quiescence sees this node at depth 1 and the main search at depth 2.
  constexpr const char* kOnlyMove = "8/8/8/1k6/8/7B/r7/r6K w - - 99 80";
  run_exact_both({"in check at clock 100, quiescence", kOnlyMove, {}, 1, "h3f1", kDraw});
  run_exact_both({"in check at clock 100, main search", kOnlyMove, {}, 2, "h3f1", kDraw});
}

// Kh8 is the only move that does not reset the clock, and Re8 then mates on the hundredth ply. If
// the main search took that for a draw, Kh8 would look better than any pawn move, after which
// White keeps at least the present material: 500 + 330 against 300.
TEST(SearchExact, MateOnTheHundredthPlyInsideTheMainSearch) {
  auto pos = Position::from_fen("6k1/5ppp/8/8/1B6/8/8/K3R3 b - - 98 80");
  ASSERT_TRUE(pos.has_value());
  for (const std::size_t size : kTableSizes) {
    SCOPED_TRACE(table_name(size));
    TranspositionTable tt(size);
    const SearchResult result = search(*pos, depth_limit(3, Evaluator::kMaterial), tt);
    EXPECT_LE(result.score, -530);
    EXPECT_NE(Position::to_uci(result.best_move), "g8h8");
  }
}

TEST(SearchExact, InsufficientMaterial) {
  constexpr const char* kFen = "4k3/8/8/8/8/8/8/4KN2 w - - 0 1";
  run_exact_both({"a knight is worth nothing", kFen, {}, 1, nullptr, kDraw});
  run_exact_both({"a knight is worth nothing", kFen, {}, 2, nullptr, kDraw});
}

TEST(SearchExact, Repetition) {
  constexpr const char* kRook = "4k3/8/8/8/8/8/8/K2R4 w - - 0 1";
  constexpr const char* kPerpetual = "6k1/6p1/8/7Q/8/8/rr6/6K1 w - - 0 1";
  const std::vector<const char*> once = {"d1d2", "e8e7", "d2d1"};
  const std::vector<const char*> twice = {"d1d2", "e8e7", "d2d1", "e7e8", "d1d2", "e8e7", "d2d1"};
  run_exact_material({"second occurrence, first before the root", kRook, once, 1, nullptr, -500});
  run_exact_both({"third occurrence", kRook, twice, 1, "e7e8", kDraw});

  // Qe8+ Kh7 Qh5+ Kg8 is back at the root after 4 plies, which is not a draw yet. A fifth ply,
  // Qe8+, repeats a position from inside the search. Below 0 at depth 4 is a material count (the
  // queen against two rooks and a pawn); the tables could move a small balance, so material only.
  auto pos = Position::from_fen(kPerpetual);
  ASSERT_TRUE(pos.has_value());
  for (const std::size_t size : kTableSizes) {
    SCOPED_TRACE(table_name(size));
    TranspositionTable tt(size);
    EXPECT_LT(search(*pos, depth_limit(4, Evaluator::kMaterial), tt).score, 0);
  }
  // White must check at every move, or Ra1 mates, and Black's replies are forced. No line wins
  // material worth more than the 200 White is behind, and the reachable balances (-200, -100 for
  // the g7 pawn, +300 for a rook) are too far from 0 for the tables to change the sign.
  run_exact_both({"perpetual check", kPerpetual, {}, 5, nullptr, kDraw});
}

TEST(SearchExact, QuiescenceSeesTheRecapture) {
  auto pos = Position::from_fen("4k3/8/3p4/4p3/8/8/8/K3Q3 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  for (const std::size_t size : kTableSizes) {
    SCOPED_TRACE(table_name(size));
    TranspositionTable tt(size);
    const SearchResult result = search(*pos, depth_limit(1, Evaluator::kMaterial), tt);
    EXPECT_EQ(result.score, 700);
    EXPECT_NE(Position::to_uci(result.best_move), "e1e5");
    // No hand sum for the HCE, but a queen against two pawns stays ahead, and Qxe5 still loses it.
    const SearchResult hce = search(*pos, depth_limit(1, Evaluator::kHce), tt);
    EXPECT_GT(hce.score, 0);
    EXPECT_NE(Position::to_uci(hce.best_move), "e1e5");
  }
}

// The pawn reaches b7 inside the main search and promotes on an empty square in quiescence.
TEST(SearchExact, QuiescenceSeesTheQuietPromotion) {
  run_exact_material({"quiet promotion", "8/8/1P6/8/7k/8/8/K7 w - - 0 1", {}, 2, "b6b7", 900});
}

// Plain negamax: the same rules as the engine, but every move of every node is searched and
// nothing is ever cut off. It also tracks repetitions itself, by counting equal keys in the whole
// history, instead of using Position::is_repetition, and picks the quiescence moves from the full
// list of legal moves.
class PlainSearch {
 public:
  // `keys` holds the key of every position of the game, the current one last.
  PlainSearch(Position& pos, std::vector<std::uint64_t> keys, Evaluator evaluator)
      : pos_(pos), keys_(std::move(keys)), root_(keys_.size() - 1), evaluator_(evaluator) {}

  struct RootMove {
    Move move;
    int score;
  };

  struct Result {
    int score = -kInfinity;
    // Every root move with its exact score.
    std::vector<RootMove> moves;
    std::uint64_t nodes = 0;
  };

  // The position must have a legal move.
  Result run(int depth) {
    Result result;
    nodes_ = 1;
    MoveList moves;
    pos_.legal_moves(moves);
    for (const Move move : moves) {
      const int score = after(move, [&] { return -main_search(depth - 1, 1); });
      result.moves.push_back({move, score});
      result.score = std::max(result.score, score);
    }
    result.nodes = nodes_;
    return result;
  }

 private:
  template <typename Search>
  int after(Move move, Search&& child) {
    ++nodes_;
    pos_.make(move);
    keys_.push_back(pos_.key());
    const int score = child();
    keys_.pop_back();
    pos_.unmake();
    return score;
  }

  bool is_repeated() const {
    int up_to_root = 0;
    int in_search = 0;
    for (std::size_t i = 0; i + 1 < keys_.size(); ++i) {
      if (keys_[i] == keys_.back()) ++(i > root_ ? in_search : up_to_root);
    }
    return in_search >= 1 || up_to_root >= 2;
  }

  int main_search(int depth, int ply) {
    if (depth == 0) return quiescence(ply);
    if (is_repeated() || pos_.is_insufficient_material()) return kDraw;
    MoveList moves;
    pos_.legal_moves(moves);
    if (moves.empty()) return pos_.in_check() ? -(kMate - ply) : kDraw;
    if (pos_.halfmove_clock() >= 100) return kDraw;
    int best = -kInfinity;
    for (const Move move : moves) {
      best = std::max(best, after(move, [&] { return -main_search(depth - 1, ply + 1); }));
    }
    return best;
  }

  int quiescence(int ply) {
    if (is_repeated() || pos_.is_insufficient_material()) return kDraw;
    if (ply >= kMaxPly) return evaluate(pos_, evaluator_);
    MoveList moves;
    pos_.legal_moves(moves);
    const bool in_check = pos_.in_check();
    if (in_check && moves.empty()) return -(kMate - ply);
    if (pos_.halfmove_clock() >= 100) return kDraw;
    int best = in_check ? -kInfinity : evaluate(pos_, evaluator_);
    for (const Move move : moves) {
      if (!in_check && !is_tactical(move)) continue;
      best = std::max(best, after(move, [&] { return -quiescence(ply + 1); }));
    }
    return best;
  }

  bool is_tactical(Move move) const {
    const MoveFacts facts = pos_.move_facts(move);
    if (facts.promotion != Piece::NONE) return facts.promotion.type() == PieceType::QUEEN;
    return facts.captured != Piece::NONE;
  }

  Position& pos_;
  std::vector<std::uint64_t> keys_;
  std::size_t root_;
  Evaluator evaluator_;
  std::uint64_t nodes_ = 0;
};

struct ComparedCase {
  const char* why;
  const char* fen;
  std::vector<const char*> history;
  int max_depth;
};

// The score must be the plain one, and the move must be one that has it. Several moves can share
// the best score, and the order of the moves decides which of them is returned. A move chosen on a
// mere bound would have a lower exact score.
void expect_agrees(const SearchResult& result, const PlainSearch::Result& expected) {
  EXPECT_EQ(result.score, expected.score);
  const auto found =
      std::find_if(expected.moves.begin(), expected.moves.end(),
                   [&](const PlainSearch::RootMove& m) { return m.move == result.best_move; });
  ASSERT_NE(found, expected.moves.end()) << Position::to_uci(result.best_move) << " is not legal";
  EXPECT_EQ(found->score, expected.score) << Position::to_uci(result.best_move);
}

// Up to this depth the table must not change the score either. Two lines that meet do so with the
// same depth left, so an entry holds just the value that the search would find. From depth 5 on a
// deeper entry can be used, and scores may differ without being wrong. The one exception, a
// repetition of ply 1 at ply 5 through an evasion in quiescence, does not occur in these cases.
constexpr int kExactTableDepth = 4;

enum class BestMove {
  // A best move of the depth before is still one.
  kStays,
  // None of them is, and after a rise none of them even reaches the score that is 30 higher.
  kChanges,
  // Depends on the evaluator.
  kNotStated,
};

// Positions whose score changes by more than a small step from one depth to the next. A search that
// starts an iteration with a window around the previous score has to notice that the score left it.
// Most positions above keep their score, or stop at a depth where no such window is used.
//
// They come from a seeded random search over small sets of pieces: for each row the first one found
// whose plain scores fit, with no choice by hand and before the engine had such windows. The
// changes 30 and 120 are the ones that matter; on the bounds of a window a score is no longer
// exact, so changes by just that much have rows of their own.
struct ScoreChange {
  const char* why;
  const char* fen;
  // The change is that from the depth before.
  int depth;
  int min_change;
  int max_change;
  BestMove best_move;
  // The exact changes are sums of piece values, which the HCE does not reproduce. Two ordinary rows
  // held by the HCE before its tables were tuned and no longer do (docs/decisions.md D-048).
  bool material_only = false;
};

// Between two ordinary scores no change is this large.
constexpr int kMateJump = 20000;

const std::vector<ScoreChange>& score_changes() {
  static const std::vector<ScoreChange> kChanges = {
      {"falls by 31 to 119", "8/6n1/k7/6P1/2K1P2p/1r5P/8/8 w - - 0 1", 4, -119, -31,
       BestMove::kStays},
      {"falls by 31 to 119, other move", "7K/7p/8/pP3k2/8/8/8/8 b - - 0 1", 5, -119, -31,
       BestMove::kChanges},
      {"falls by more than 120", "8/2K5/8/1P6/8/1k6/2P5/8 b - - 0 1", 5, -kMateJump, -121,
       BestMove::kStays},
      {"falls by more than 120, other move", "2k5/2P5/1K1P4/8/1P3p1N/8/8/8 b - - 0 1", 4,
       -kMateJump, -121, BestMove::kChanges},
      {"rises by 31 to 119", "1k6/1P6/8/P7/8/8/5KP1/8 b - - 0 1", 4, 31, 119, BestMove::kStays,
       true},
      {"rises by 31 to 119, other move", "8/p7/b7/P7/2P5/3pk3/8/7K b - - 0 1", 4, 31, 119,
       BestMove::kChanges},
      {"rises by more than 120", "7k/8/P5PP/8/6pp/8/8/Kr6 w - - 0 1", 4, 121, kMateJump,
       BestMove::kStays},
      {"rises by more than 120, other move", "8/6P1/3Pp3/1k6/7K/8/8/8 w - - 0 1", 4, 121, kMateJump,
       BestMove::kChanges, true},
      {"falls by just 30", "1B6/8/8/5pP1/8/K3rp2/8/k7 w - - 0 1", 4, -30, -30, BestMove::kStays,
       true},
      {"falls by just 120", "8/8/3P4/6P1/P3P2K/5N2/2P5/2k5 b - - 0 1", 4, -120, -120,
       BestMove::kChanges, true},
      {"rises by just 30", "8/6K1/8/7P/8/8/5kPP/1b6 w - - 0 1", 4, 30, 30, BestMove::kChanges,
       true},
      {"rises by just 120", "8/3K4/4p1p1/8/8/4p1N1/3k4/8 b - - 0 1", 4, 120, 120, BestMove::kStays,
       true},
      {"rises to a winning mate", "8/2k3P1/2P5/1K4R1/8/8/8/1N6 w - - 0 1", 4, kMateJump, kInfinity,
       BestMove::kNotStated},
      {"falls to a losing mate", "8/8/7p/3q1pkr/P7/8/8/4K3 w - - 0 1", 4, -kInfinity, -kMateJump,
       BestMove::kStays},
  };
  return kChanges;
}

// Checked with the plain search alone, so that a row says something about the position and not
// about the engine.
TEST(SearchScoreChange, ThePlainScoresChangeAsStated) {
  for (const ScoreChange& c : score_changes()) {
    for (const Evaluator evaluator : kBothEvaluators) {
      if (c.material_only && evaluator != Evaluator::kMaterial) continue;
      SCOPED_TRACE(std::string(c.why) + ": " + c.fen + ", " + evaluator_name(evaluator));
      Position pos = parse(c.fen);
      PlainSearch plain(pos, {pos.key()}, evaluator);
      // A mate score at an earlier depth would end the search or open its window too early.
      for (int depth = 1; depth < c.depth; ++depth) {
        EXPECT_FALSE(is_mate_score(plain.run(depth).score));
      }
      const PlainSearch::Result before = plain.run(c.depth - 1);
      const PlainSearch::Result after = plain.run(c.depth);
      const int change = after.score - before.score;
      EXPECT_GE(change, c.min_change);
      EXPECT_LE(change, c.max_change);
      EXPECT_EQ(is_mate_score(after.score), std::abs(change) >= kMateJump);
      bool stays_best = false;
      bool reaches_the_bound = false;
      ASSERT_EQ(before.moves.size(), after.moves.size());
      for (std::size_t i = 0; i < before.moves.size(); ++i) {
        ASSERT_EQ(before.moves[i].move, after.moves[i].move);
        if (before.moves[i].score != before.score) continue;
        stays_best = stays_best || after.moves[i].score == after.score;
        reaches_the_bound = reaches_the_bound || after.moves[i].score >= before.score + 30;
      }
      if (c.best_move == BestMove::kNotStated) continue;
      EXPECT_EQ(stays_best, c.best_move == BestMove::kStays);
      if (c.best_move == BestMove::kChanges) {
        EXPECT_FALSE(reaches_the_bound);
      }
    }
  }
}

// Alpha-beta may only skip work, never change the answer.
std::vector<ComparedCase> compared_cases() {
  constexpr const char* kRook = "4k3/8/8/8/8/8/8/K2R4 w - - 0 1";
  const std::vector<const char*> once = {"d1d2", "e8e7", "d2d1"};
  const std::vector<const char*> twice = {"d1d2", "e8e7", "d2d1", "e7e8", "d1d2", "e8e7", "d2d1"};
  std::vector<ComparedCase> cases = {
      {"start position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", {}, 2},
      {"CPW position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", {}, 4},
      {"promotion race", "8/P6k/8/8/8/8/p6K/8 w - - 0 1", {}, 3},
      {"capturing promotion", "1n5k/P7/8/8/8/8/6p1/K6R b - - 0 1", {}, 3},
      {"en passant", "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1", {}, 5},
      {"en passant, black pushes", "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", {}, 5},
      {"rook checks", "7k/8/8/8/8/8/R7/1R2K3 w - - 0 1", {}, 3},
      {"queen against rook", "3k4/8/8/3r4/8/8/3Q4/3K4 b - - 0 1", {}, 3},
      {"checks and captures", "3rk3/3p4/8/8/8/8/3Q1n2/3RK3 w - - 0 1", {}, 3},
      {"stalemate", "k7/P7/2K5/8/8/8/8/8 w - - 0 1", {}, 5},
      {"stalemate by the queen", "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", {}, 3},
      {"high clock", "4k3/8/8/8/8/8/3p4/K2R4 w - - 96 80", {}, 4},
      {"high clock and mate", "6k1/5ppp/8/8/8/8/8/K3R3 w - - 97 80", {}, 3},
      {"clock above 100 at the root", "4k3/8/8/8/8/8/8/K2R4 w - - 120 90", {}, 3},
      {"one earlier occurrence", kRook, once, 4},
      {"two earlier occurrences", kRook, twice, 4},
      {"perpetual check", "6k1/6p1/8/7Q/8/8/rr6/6K1 w - - 0 1", {}, 3},
  };
  for (const ScoreChange& c : score_changes()) cases.push_back({c.why, c.fen, {}, c.depth});
  return cases;
}

void expect_equals_plain_negamax(Evaluator evaluator) {
  std::uint64_t plain_nodes = 0;
  std::array<std::uint64_t, std::size(kExactFeatureSets)> nodes{};
  TranspositionTable off(0);
  TranspositionTable tt(1);
  for (const ComparedCase& c : compared_cases()) {
    SCOPED_TRACE(std::string(c.why) + ": " + c.fen);
    auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    std::vector<std::uint64_t> keys = {pos->key()};
    for (const char* text : c.history) {
      const auto move = pos->parse_uci(text);
      ASSERT_TRUE(move.has_value()) << text;
      pos->make(*move);
      keys.push_back(pos->key());
    }
    for (int depth = 1; depth <= c.max_depth; ++depth) {
      SCOPED_TRACE("depth " + std::to_string(depth));
      const PlainSearch::Result expected = PlainSearch(*pos, keys, evaluator).run(depth);
      plain_nodes += expected.nodes;
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        SCOPED_TRACE(kExactFeatureSets[i].name);
        const SearchLimits limits = depth_limit(depth, evaluator, kExactFeatureSets[i].features);
        const SearchResult result = search(*pos, limits, off);
        expect_agrees(result, expected);
        nodes[i] += result.nodes;

        if (depth > kExactTableDepth) continue;
        SCOPED_TRACE("with a cleared table");
        tt.clear();
        expect_agrees(search(*pos, limits, tt), expected);
      }
    }
  }
  // A search that never cuts off gives the right answers too. The engine also counts the nodes of
  // all shallower iterations, so without cutoffs its total would be the larger one.
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    EXPECT_LT(nodes[i], plain_nodes) << kExactFeatureSets[i].name;
  }
}

// Checks the score and the best move at every depth against the plain search, under each
// evaluator and with each feature that only skips work. Both use the same evaluation function, so
// this tests the search, not the evaluation.
TEST(SearchProperty, EqualsPlainNegamax) {
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    expect_equals_plain_negamax(evaluator);
  }
}

// A lost cutoff or a bad move order changes no score, so only the node count shows it. Each limit
// lies near the geometric mean of two measured counts: that of the finished search, and the lowest
// one with a fault that the case must reveal. These are no cutoff in the main search for the main
// search cases; and no cutoff in quiescence, alpha not raised after stand pat, or captures in no
// order for the quiescence cases. The counts depend on the evaluation, so each evaluator has its
// own cases and a new evaluation needs new limits. They are passed as node limits, so that a
// failing search ends early.
TEST(SearchProperty, CutoffsKeepTheTreeSmall) {
  struct Case {
    const char* why;
    Evaluator evaluator;
    const char* fen;
    int depth;
    std::uint64_t max_nodes;
    SearchFeatures features = {.pvs = false, .null_move = false, .lmr = false, .aspiration = false};
  };
  const std::vector<Case> cases = {
      {"main search", Evaluator::kMaterial,
       "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 20000},
      // Depth 1 leaves the main search nothing to cut, and there are many captures.
      {"quiescence", Evaluator::kMaterial,
       "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 1, 260},
      {"quiescence, Kiwipete", Evaluator::kMaterial,
       "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 890},
      // Under the HCE the start position also shows a search without killers and history, whose
      // count is 3.5 times the correct one; that is the smallest fault this case must reveal.
      {"main search, killers and history", Evaluator::kHce,
       "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 6300},
      {"quiescence", Evaluator::kHce,
       "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 1, 580},
      // A child searched with an open upper end, instead of one narrowed by beta.
      {"window narrowed by beta, Kiwipete", Evaluator::kHce,
       "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 14400},
      // Zero windows only at the root, which is the smaller count here, or none at all.
      {"PVS below the root, Kiwipete",
       Evaluator::kHce,
       "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
       5,
       317000,
       {.pvs = true, .null_move = false, .lmr = false, .aspiration = false}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(std::string(c.why) + ", " + evaluator_name(c.evaluator));
    auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    SearchLimits limits = depth_limit(c.depth, c.evaluator, c.features);
    limits.nodes = c.max_nodes;
    // Without the table, so that only cutoffs and move order count.
    TranspositionTable off(0);
    EXPECT_EQ(search(*pos, limits, off).depth, c.depth);
  }
}

void expect_deterministic(Evaluator evaluator, SearchFeatures features) {
  for (const char* fen : {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                          "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"}) {
    SCOPED_TRACE(fen);
    auto pos = Position::from_fen(fen);
    ASSERT_TRUE(pos.has_value());
    const chess::Board before = pos->raw();
    const auto expect_equal = [](const SearchResult& a, const SearchResult& b) {
      EXPECT_EQ(a.best_move, b.best_move);
      EXPECT_EQ(a.score, b.score);
      EXPECT_EQ(a.depth, b.depth);
      EXPECT_EQ(a.nodes, b.nodes);
    };
    const SearchLimits limits = depth_limit(4, evaluator, features);
    TranspositionTable tt(1);
    const SearchResult first = search(*pos, limits, tt);
    EXPECT_TRUE(pos->raw().fullyEquals(before));
    EXPECT_EQ(first.depth, 4);
    EXPECT_GT(first.nodes, 0U);
    {
      SCOPED_TRACE("cleared table");
      tt.clear();
      expect_equal(search(*pos, limits, tt), first);
      EXPECT_TRUE(pos->raw().fullyEquals(before));
    }
    {
      SCOPED_TRACE("new table");
      TranspositionTable fresh(1);
      expect_equal(search(*pos, limits, fresh), first);
    }
    {
      // Nothing but the table may be carried over.
      SCOPED_TRACE("no table");
      TranspositionTable off(0);
      const SearchResult without = search(*pos, limits, off);
      expect_equal(search(*pos, limits, off), without);
    }
  }
}

TEST(SearchProperty, IsDeterministicAndRestoresThePosition) {
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const FeatureSet& set : kExactFeatureSets) {
      SCOPED_TRACE(set.name);
      expect_deterministic(evaluator, set.features);
    }
    {
      SCOPED_TRACE("null move");
      expect_deterministic(evaluator, kNullMoveOn);
    }
    {
      SCOPED_TRACE("null move and LMR");
      expect_deterministic(evaluator, kNullMoveAndLmrOn);
    }
    SCOPED_TRACE("everything on");
    expect_deterministic(evaluator, kEverythingOn);
  }
}

TEST(SearchProperty, BareKingsReachTheMaximumDepth) {
  auto pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const std::size_t size : kTableSizes) {
      SCOPED_TRACE(table_name(size));
      TranspositionTable tt(size);
      const SearchResult result = search(*pos, depth_limit(kMaxDepth, evaluator), tt);
      EXPECT_EQ(result.depth, kMaxDepth);
      EXPECT_EQ(result.score, kDraw);
    }
  }
}

// The default matters: callers that do not choose, such as search_legal_test.cpp and later bench
// and UCI, get the handcrafted evaluation.
TEST(SearchProperty, TheDefaultEvaluatorIsTheHce) {
  EXPECT_EQ(SearchLimits{}.evaluator, Evaluator::kHce);
}

// A feature becomes a default only after its match (docs/decisions.md D-038).
TEST(SearchProperty, AcceptedFeaturesAreOnByDefault) {
  EXPECT_TRUE(SearchLimits{}.features.pvs);
  EXPECT_TRUE(SearchLimits{}.features.null_move);
  EXPECT_TRUE(SearchLimits{}.features.lmr);
  EXPECT_TRUE(SearchLimits{}.features.aspiration);
}

// PVS changes no score, so only the node count shows that the switch reaches the search.
TEST(SearchProperty, PvsChangesTheNodeCount) {
  Position pos = Position::startpos();
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    TranspositionTable off(0);
    const SearchResult without = search(pos, depth_limit(5, evaluator), off);
    const SearchResult with =
        search(pos,
               depth_limit(5, evaluator,
                           {.pvs = true, .null_move = false, .lmr = false, .aspiration = false}),
               off);
    EXPECT_EQ(with.score, without.score);
    EXPECT_NE(with.nodes, without.nodes);
  }
}

// Null move pruning (docs/decisions.md D-040).

constexpr const char* kFourKnights =
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";

TEST(SearchNullMove, ChangesTheNodeCount) {
  Position pos = parse(kFourKnights);
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    TranspositionTable off(0);
    EXPECT_NE(search(pos, depth_limit(5, evaluator, kNullMoveOn), off).nodes,
              search(pos, depth_limit(5, evaluator, kNullMoveOff), off).nodes);
  }
}

// Neither side has a piece besides pawns and king, so the switch must make no difference at all.
TEST(SearchNullMove, IsNotTriedWithoutAPiece) {
  Position pos = parse("8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1");
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    TranspositionTable off(0);
    const SearchResult with = search(pos, depth_limit(8, evaluator, kNullMoveOn), off);
    const SearchResult without = search(pos, depth_limit(8, evaluator, kNullMoveOff), off);
    EXPECT_EQ(with.nodes, without.nodes);
    EXPECT_EQ(with.score, without.score);
    EXPECT_EQ(with.best_move, without.best_move);
  }
}

// Counts taken from this search, not derived by hand: they show that something changed, not what is
// right. They are here for faults that no score reveals: a pass tried in a node with an open window
// (the rook ending with a pawn) or whatever the evaluation says, a null child searched at the wrong
// ply, and nodes after a pass left out of the count. Material only, so that tuning the HCE leaves
// them alone.
TEST(SearchNullMove, NodeCountsArePinned) {
  struct Case {
    const char* why;
    const char* fen;
    int depth;
    std::uint64_t nodes;
  };
  constexpr Case kCases[] = {
      {"four knights", kFourKnights, 6, 40143},
      {"rook ending with many mates", "8/8/8/8/4k3/8/r7/3R2K1 b - - 0 1", 8, 11647},
      {"queen against rook", "3k4/8/8/3r4/8/8/3Q4/3K4 b - - 0 1", 7, 1408},
      {"rook ending with a pawn", "8/K6R/8/p7/8/3r2k1/7R/8 b - - 0 1", 5, 4254},
  };
  for (const Case& c : kCases) {
    SCOPED_TRACE(c.why);
    Position pos = parse(c.fen);
    TranspositionTable tt(1);
    EXPECT_EQ(search(pos, depth_limit(c.depth, Evaluator::kMaterial, kNullMoveOn), tt).nodes,
              c.nodes);
  }
}

// A mate that rests on a pass is unproven, so it must not leave the node that passed. The table is
// filled so that every pass of Black, after Rd8+ Kxd8 and any move of White, leads to White being
// mated. If those nodes returned the mate, every reply of White would lose to it, and the position
// after Kxd8 would be stored as lost by mate, which no line has shown. White gives up the rook with
// check, because Black could otherwise pass one move earlier and cut the line off there.
TEST(SearchNullMove, AMateAfterAPassIsNotClaimed) {
  constexpr int kDepth = 7;  // Black's node at ply 3 has depth 4, so its null child is not a leaf
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    Position pos = parse("4k3/r6p/8/8/8/8/7P/3RK3 w - - 0 1");
    TranspositionTable tt(16);
    for (const char* text : {"d1d8", "e8d8"}) {
      const std::optional<Move> move = pos.parse_uci(text);
      ASSERT_TRUE(move.has_value()) << text;
      pos.make(*move);
    }
    const std::uint64_t after_capture = pos.key();
    MoveList replies;
    pos.legal_moves(replies);
    ASSERT_GT(replies.size(), 0);
    for (const Move reply : replies) {
      pos.make(reply);
      ASSERT_FALSE(pos.in_check());
      pos.make_null();
      tt.store(pos.key(), 4, 20, -(kMate - 10), Bound::kExact, Move(Move::NO_MOVE));
      pos.unmake_null();
      pos.unmake();
    }
    pos.unmake();
    pos.unmake();
    search(pos, depth_limit(kDepth, evaluator, kNullMoveOn), tt);
    const std::optional<TTHit> hit = tt.probe(after_capture, 2);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->depth, kDepth - 2);
    EXPECT_FALSE(is_mate_score(hit->score)) << hit->score;
  }
}

// The state that a pass touches: the repetition history, the halfmove clock and the en passant
// square. The plain search has no null move and counts repetitions on its own, so it gives the true
// score. Null move pruning need not reach it everywhere. In these positions it does, mostly since
// the material or the rules leave no close decision. The row where both sides may pass was chosen
// by trying: with the pawn on e2 the pruning misses the exact score under the HCE (D-048).
TEST(SearchNullMove, KeepsTheDrawRulesAndEnPassant) {
  constexpr const char* kRook = "4k3/8/8/8/8/8/8/K2R4 w - - 0 1";
  const std::vector<ComparedCase> cases = {
      {"one earlier occurrence", kRook, {"d1d2", "e8e7", "d2d1"}, 6},
      {"two earlier occurrences",
       kRook,
       {"d1d2", "e8e7", "d2d1", "e7e8", "d1d2", "e8e7", "d2d1"},
       5},
      {"clock 95", "4k3/8/8/8/8/8/8/K2R4 w - - 95 80", {}, 6},
      {"clock 96", "4k3/8/8/8/8/8/8/K2R4 w - - 96 80", {}, 5},
      {"clock 95, both sides may pass", "4k1n1/8/8/8/8/8/3P4/4K1N1 w - - 95 80", {}, 5},
      {"en passant, white pushes", "4k1n1/8/8/8/3p4/8/4P3/4K1N1 w - - 0 1", {}, 5},
      {"en passant, black pushes", "4kn2/3p4/8/4P3/8/8/8/4KN2 b - - 0 1", {}, 5},
  };
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const ComparedCase& c : cases) {
      SCOPED_TRACE(std::string(c.why) + ": " + c.fen);
      Position pos = parse(c.fen);
      std::vector<std::uint64_t> keys = {pos.key()};
      for (const char* text : c.history) {
        const std::optional<Move> move = pos.parse_uci(text);
        ASSERT_TRUE(move.has_value()) << text;
        pos.make(*move);
        keys.push_back(pos.key());
      }
      const chess::Board before = pos.raw();
      TranspositionTable off(0);
      const SearchResult with = search(pos, depth_limit(c.max_depth, evaluator, kNullMoveOn), off);
      EXPECT_TRUE(pos.raw().fullyEquals(before));
      EXPECT_NE(with.nodes,
                search(pos, depth_limit(c.max_depth, evaluator, kNullMoveOff), off).nodes)
          << "precondition: null move must act";
      expect_agrees(with, PlainSearch(pos, keys, evaluator).run(c.max_depth));
    }
  }
}

// Late move reductions (docs/decisions.md D-042).

constexpr const char* kKiwipete =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

TEST(SearchLmr, ChangesTheNodeCount) {
  Position pos = parse(kFourKnights);
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    TranspositionTable off(0);
    EXPECT_NE(search(pos, depth_limit(5, evaluator, kLmrOn), off).nodes,
              search(pos, depth_limit(5, evaluator, kLmrOff), off).nodes);
  }
}

void expect_same_search(const char* fen, int depth, SearchFeatures a, SearchFeatures b) {
  Position pos = parse(fen);
  for (const Evaluator evaluator : kBothEvaluators) {
    for (const std::size_t size : kTableSizes) {
      SCOPED_TRACE(std::string(fen) + " depth " + std::to_string(depth) + ", " +
                   evaluator_name(evaluator) + ", " + table_name(size));
      TranspositionTable first_table(size);
      TranspositionTable second_table(size);
      const SearchResult first = search(pos, depth_limit(depth, evaluator, a), first_table);
      const SearchResult second = search(pos, depth_limit(depth, evaluator, b), second_table);
      EXPECT_EQ(first.nodes, second.nodes);
      EXPECT_EQ(first.score, second.score);
      EXPECT_EQ(first.best_move, second.best_move);
    }
  }
}

// The root is not reduced, and a node below it needs depth 3, so nothing can change before a root
// depth of 4.
TEST(SearchLmr, DoesNothingUpToRootDepthThree) {
  for (const char* fen : {kFourKnights, kKiwipete}) {
    for (int depth = 1; depth <= 3; ++depth) expect_same_search(fen, depth, kLmrOn, kLmrOff);
  }
}

// Only the zero-window searches of PVS are reduced.
TEST(SearchLmr, DoesNothingWithoutPvs) {
  expect_same_search(kFourKnights, 5,
                     {.pvs = false, .null_move = false, .lmr = true, .aspiration = false},
                     {.pvs = false, .null_move = false, .lmr = false, .aspiration = false});
}

// The search with PVS, and with or without late move reductions and aspiration windows, written a
// second time from the rules in docs/decisions.md D-042 and D-044, without a table and without null
// move pruning. It counts nodes at the caller: one for each search of the root and one for each
// search of a child, of which a move can have up to three. The engine counts in the node that is
// entered, so the two totals agree only if no search is left out. The move order is shared with the
// engine, since it decides which moves are late.
class CountingSearch {
 public:
  CountingSearch(Position& pos, Evaluator evaluator, bool lmr, bool aspiration = false)
      : pos_(pos), evaluator_(evaluator), lmr_(lmr), aspiration_(aspiration) {}

  // A search of the root whose score was not inside its window. The counts are those of the whole
  // run, before its first and after its last node.
  struct FailedSearch {
    int depth;
    bool high;
    std::uint64_t begin;
    std::uint64_t end;
    Move move;  // the best move when it ended
  };

  // What an iteration leaves once a score lies inside the window.
  struct Iteration {
    int score;
    Move move;
    std::uint64_t nodes;  // of the whole run up to here
  };

  void run(int max_depth) {
    for (int depth = 1; depth <= max_depth; ++depth) {
      if (aspiration_ && depth >= 4 && !is_mate_score(score)) {
        aspire(depth);
      } else {
        full_window(depth);
      }
      iterations.push_back({score, root_move, nodes});
      if (aspiration_) {
        if (kMate - std::abs(score) <= depth) return;
      } else {
        // The searches compared must not end early on a mate, which is a rule of its own.
        ASSERT_FALSE(is_mate_score(score));
      }
    }
  }

  // One for each depth from 1.
  std::vector<Iteration> iterations;
  std::vector<FailedSearch> failed;

  int score = 0;
  Move root_move = Move(Move::NO_MOVE);
  std::uint64_t nodes = 0;
  // Nodes of reduced searches whose move was then searched again, and of the searches at the normal
  // depth with a zero window that repeated them.
  std::uint64_t nodes_in_reduced = 0;
  std::uint64_t nodes_in_repeated = 0;

 private:
  void full_window(int depth) {
    ++nodes;
    score = main_search(-kInfinity, kInfinity, depth, 0);
  }

  void aspire(int depth) {
    constexpr int kOpen = 3 * kMate;  // so far away that no score reaches the bound
    constexpr int kDistances[] = {30, 120, kOpen};
    const int centre = score;
    const Move move_before = root_move;
    int below = 0;
    int above = 0;
    while (true) {
      const int alpha = std::max(centre - kDistances[below], -kInfinity);
      const int beta = std::min(centre + kDistances[above], kInfinity);
      const std::uint64_t begin = nodes++;
      score = main_search(alpha, beta, depth, 0);
      if (score > alpha && score < beta) return;
      const bool high = score >= beta;
      failed.push_back({depth, high, begin, nodes, root_move});
      ++(high ? above : below);
      if (!high) root_move = move_before;
      if (is_mate_score(score)) below = above = 2;
    }
  }

  int child(int alpha, int beta, int depth, int ply) {
    ++nodes;
    return -main_search(-beta, -alpha, depth - 1, ply + 1);
  }

  int main_search(int alpha, int beta, int depth, int ply) {
    if (depth == 0) return quiescence(alpha, beta, ply);
    if (ply > 0 && (pos_.is_repetition(ply) || pos_.is_insufficient_material())) return kDraw;
    MoveList moves;
    pos_.legal_moves(moves);
    const bool in_check = pos_.in_check();
    if (moves.empty()) return in_check ? -(kMate - ply) : kDraw;
    if (ply > 0 && pos_.halfmove_clock() >= 100) return kDraw;
    Killers& killers = killers_[static_cast<std::size_t>(ply)];
    score_moves(pos_, moves, ply == 0 ? root_move : Move(Move::NO_MOVE), killers, history_);
    int best = -kInfinity;
    for (int i = 0; i < moves.size(); ++i) {
      const Move move = pick_move(moves, i);
      const bool quiet = is_quiet(pos_, move);
      const bool killer = move == killers.first() || move == killers.second();
      pos_.make(move);
      int value = 0;
      if (i == 0) {
        value = child(alpha, beta, depth, ply);
      } else {
        const bool reduce = lmr_ && ply > 0 && depth >= 3 && i >= 3 && quiet && !killer &&
                            !in_check && !pos_.in_check();
        bool above = true;
        if (reduce) {
          const int reduction = depth >= 6 && i >= 6 ? 2 : 1;
          const std::uint64_t before = nodes;
          value = child(alpha, alpha + 1, depth - reduction, ply);
          above = value > alpha;
          if (above) nodes_in_reduced += nodes - before;
        }
        if (above) {
          const std::uint64_t before = nodes;
          value = child(alpha, alpha + 1, depth, ply);
          if (reduce) nodes_in_repeated += nodes - before;
          if (value > alpha && value < beta) value = child(alpha, beta, depth, ply);
        }
      }
      pos_.unmake();
      if (value > best) {
        best = value;
        if (ply == 0) root_move = move;
      }
      alpha = std::max(alpha, best);
      if (alpha >= beta) {
        if (quiet) {
          killers.add(move);
          history_.add_cutoff(pos_.side_to_move(), move, depth);
        }
        break;
      }
    }
    return best;
  }

  int quiescence(int alpha, int beta, int ply) {
    if (pos_.is_repetition(ply) || pos_.is_insufficient_material()) return kDraw;
    if (ply >= kMaxPly) return evaluate(pos_, evaluator_);
    MoveList moves;
    int best = -kInfinity;
    if (pos_.in_check()) {
      pos_.legal_moves(moves);
      if (moves.empty()) return -(kMate - ply);
    }
    if (pos_.halfmove_clock() >= 100) return kDraw;
    if (!pos_.in_check()) {
      best = evaluate(pos_, evaluator_);
      if (best >= beta) return best;
      alpha = std::max(alpha, best);
      pos_.legal_tactical_moves(moves);
    }
    score_moves(pos_, moves, Move(Move::NO_MOVE), Killers(), history_);
    for (int i = 0; i < moves.size(); ++i) {
      pos_.make(pick_move(moves, i));
      ++nodes;
      best = std::max(best, -quiescence(-beta, -alpha, ply + 1));
      pos_.unmake();
      alpha = std::max(alpha, best);
      if (alpha >= beta) break;
    }
    return best;
  }

  Position& pos_;
  Evaluator evaluator_;
  bool lmr_;
  bool aspiration_;
  std::array<Killers, kMaxPly> killers_;
  History history_;
};

// Matches are played at equal node counts, so a search that is not counted would be free work for
// one side. The run without LMR shows that the second search agrees with the engine before
// reductions come in.
TEST(SearchLmr, NodesOfReducedAndRepeatedSearchesAreCounted) {
  struct Case {
    const char* fen;
    int depth;
  };
  constexpr Case kCases[] = {
      {kFourKnights, 6},
      {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7},
      // Depth 7 reaches nodes of depth 6, where late moves lose two plies.
      {"8/K6R/8/p7/8/3r2k1/7R/8 b - - 0 1", 7},
  };
  for (const Case& c : kCases) {
    Position pos = parse(c.fen);
    for (const Evaluator evaluator : kBothEvaluators) {
      for (const bool lmr : {false, true}) {
        SCOPED_TRACE(std::string(c.fen) + ", " + evaluator_name(evaluator) +
                     (lmr ? ", LMR on" : ", LMR off"));
        CountingSearch expected(pos, evaluator, lmr);
        expected.run(c.depth);
        if (HasFatalFailure()) return;
        if (lmr) {
          ASSERT_GT(expected.nodes_in_reduced, 0U) << "precondition: a reduced move is repeated";
          ASSERT_GT(expected.nodes_in_repeated, 0U);
        }
        TranspositionTable off(0);
        SearchLimits limits = depth_limit(c.depth, evaluator, lmr ? kLmrOn : kLmrOff);
        const SearchResult result = search(pos, limits, off);
        EXPECT_EQ(result.nodes, expected.nodes);
        EXPECT_EQ(result.score, expected.score);
        EXPECT_EQ(result.best_move, expected.root_move);
        // The limit sees the same count: exactly this many nodes are enough, one fewer is not.
        limits.nodes = expected.nodes;
        EXPECT_EQ(search(pos, limits, off).depth, c.depth);
        limits.nodes = expected.nodes - 1;
        EXPECT_EQ(search(pos, limits, off).depth, c.depth - 1);
      }
    }
  }
}

// A reduced move that seems to beat alpha must be searched again at the normal depth. After Kg8, or
// b6 in the second position, White promotes on ply 5, which quiescence sees at depth 4. The search
// of a late reply of Black, one ply shallower, ends before that, so the reply looks good and would
// refute the best root move if its reduced score counted. The plain search has no reductions and
// gives the true score and move. With reductions the two need not agree everywhere; here they must,
// because the only wrong reduced scores lie above alpha, where the second search corrects them.
TEST(SearchLmr, AReducedScoreAboveAlphaIsCorrected) {
  constexpr int kDepth = 4;
  for (const char* fen :
       {"7K/8/5k1P/8/8/8/3P4/8 w - - 0 1", "6k1/8/8/1P3p2/1Q6/8/8/4K3 w - - 0 1"}) {
    for (const Evaluator evaluator : kBothEvaluators) {
      SCOPED_TRACE(std::string(fen) + ", " + evaluator_name(evaluator));
      Position pos = parse(fen);
      TranspositionTable off(0);
      const SearchResult result = search(pos, depth_limit(kDepth, evaluator, kLmrOn), off);
      EXPECT_NE(result.nodes, search(pos, depth_limit(kDepth, evaluator, kLmrOff), off).nodes)
          << "precondition: a move must be reduced";
      expect_agrees(result, PlainSearch(pos, {pos.key()}, evaluator).run(kDepth));
    }
  }
}

// Counts taken from this search, as in SearchNullMove.NodeCountsArePinned: they show that something
// changed, not what is right. They are here for faults that change only which moves are reduced:
// captures, promotions or killers, moves that give check, moves out of check, root moves, and a
// wrong index or depth for one or two plies. With null move pruning and a table, as the engine
// plays; material only, so that tuning the HCE leaves them alone.
TEST(SearchLmr, NodeCountsArePinned) {
  struct Case {
    const char* why;
    const char* fen;
    int depth;
    std::uint64_t nodes;
  };
  constexpr Case kCases[] = {
      {"CPW position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 8, 13782},
      {"CPW position 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 7, 43453},
      {"four knights", kFourKnights, 7, 48272},
  };
  for (const Case& c : kCases) {
    SCOPED_TRACE(c.why);
    Position pos = parse(c.fen);
    TranspositionTable tt(1);
    EXPECT_EQ(search(pos, depth_limit(c.depth, Evaluator::kMaterial, kNullMoveAndLmrOn), tt).nodes,
              c.nodes);
  }
}

// Aspiration windows (docs/decisions.md D-044). The positions whose score leaves the window are in
// score_changes(), and every comparison with the plain search above runs on them with this feature.

constexpr SearchFeatures kAspirationOff = {
    .pvs = true, .null_move = false, .lmr = false, .aspiration = false};
constexpr SearchFeatures kAspirationOn = {
    .pvs = true, .null_move = false, .lmr = false, .aspiration = true};

TEST(SearchAspiration, ChangesTheNodeCount) {
  Position pos = parse(kFourKnights);
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    TranspositionTable off(0);
    EXPECT_NE(search(pos, depth_limit(5, evaluator, kAspirationOn), off).nodes,
              search(pos, depth_limit(5, evaluator, kAspirationOff), off).nodes);
  }
}

// The scores of the first depths say little about the next ones, so those start without a window.
TEST(SearchAspiration, DoesNothingUpToDepthThree) {
  for (const char* fen : {kFourKnights, kKiwipete}) {
    for (int depth = 1; depth <= 3; ++depth) {
      expect_same_search(fen, depth, kAspirationOn, kAspirationOff);
      expect_same_search(fen, depth, kEverythingOn, kNullMoveAndLmrOn);
    }
  }
}

// Each completed depth is reported once, with the score of a search with the full window. A search
// that failed has only a bound, which must not be shown as a score.
TEST(SearchAspiration, ReportsOnlyScoresInsideTheWindow) {
  for (const ScoreChange& c : score_changes()) {
    for (const Evaluator evaluator : kBothEvaluators) {
      for (const bool pvs : {false, true}) {
        SCOPED_TRACE(std::string(c.why) + ": " + c.fen + ", " + evaluator_name(evaluator) +
                     (pvs ? ", PVS on" : ", PVS off"));
        Position pos = parse(c.fen);
        SearchLimits limits = depth_limit(
            c.depth, evaluator, {.pvs = pvs, .null_move = false, .lmr = false, .aspiration = true});
        std::vector<SearchResult> calls;
        limits.on_iteration = [&calls](const SearchResult& r) { calls.push_back(r); };
        TranspositionTable off(0);
        search(pos, limits, off);
        ASSERT_EQ(calls.size(), static_cast<std::size_t>(c.depth));
        PlainSearch plain(pos, {pos.key()}, evaluator);
        for (int depth = 1; depth <= c.depth; ++depth) {
          SCOPED_TRACE("depth " + std::to_string(depth));
          const SearchResult& call = calls[static_cast<std::size_t>(depth - 1)];
          EXPECT_EQ(call.depth, depth);
          expect_agrees(call, plain.run(depth));
        }
      }
    }
  }
}

// As for reductions, a search that is not counted would be free work in a match. The count also
// shows the exact windows, since a different one cuts off elsewhere: the first depth, the steps,
// their centre, a side that widens although only the other one failed, and the order of the root
// moves after a fail.
TEST(SearchAspiration, NodesOfFailedSearchesAreCounted) {
  struct Case {
    std::string why;
    const char* fen;
    int depth;
  };
  std::vector<Case> cases = {
      {"four knights", kFourKnights, 6},
      {"CPW position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7},
      {"rook ending with a pawn", "8/K6R/8/p7/8/3r2k1/7R/8 b - - 0 1", 7},
      // With LMR the scores depend on the window in the next two, found by a random search with
      // CountingSearch. By material, depth 5 of the first fails high twice, then low twice, and the
      // fifth search has the full window. By the HCE, depth 5 of the second fails low, then high
      // twice, and its count would differ if the low side went back to its first step.
      {"fails high, then low", "5n2/P7/B5n1/8/K7/6P1/2k5/8 b - - 0 1", 6},
      {"fails low, then high", "5R2/1p4q1/6K1/1nQ2p2/6k1/8/5qp1/8 w - - 0 1", 6},
  };
  // One depth more than the change, so that the next iteration has to start with a new window.
  for (const ScoreChange& c : score_changes()) cases.push_back({c.why, c.fen, c.depth + 1});
  int failed_low = 0;
  int failed_high = 0;
  int low_after_high = 0;
  int high_after_low = 0;
  int after_a_mate = 0;
  for (const Case& c : cases) {
    Position pos = parse(c.fen);
    for (const Evaluator evaluator : kBothEvaluators) {
      for (const bool lmr : {false, true}) {
        SCOPED_TRACE(c.why + ": " + c.fen + ", " + evaluator_name(evaluator) +
                     (lmr ? ", LMR on" : ", LMR off"));
        CountingSearch expected(pos, evaluator, lmr, true);
        expected.run(c.depth);
        for (std::size_t i = 0; i < expected.failed.size(); ++i) {
          ++(expected.failed[i].high ? failed_high : failed_low);
          if (i == 0) continue;
          const CountingSearch::FailedSearch& before = expected.failed[i - 1];
          if (before.depth != expected.failed[i].depth || before.high == expected.failed[i].high) {
            continue;
          }
          ++(before.high ? low_after_high : high_after_low);
        }
        for (std::size_t i = 3; i + 1 < expected.iterations.size(); ++i) {
          after_a_mate += is_mate_score(expected.iterations[i].score);
        }
        const int depth = static_cast<int>(expected.iterations.size());
        SearchLimits limits = depth_limit(c.depth, evaluator, lmr ? kLmrOn : kAspirationOn);
        limits.features.aspiration = true;
        TranspositionTable off(0);
        const SearchResult result = search(pos, limits, off);
        EXPECT_EQ(result.nodes, expected.nodes);
        EXPECT_EQ(result.score, expected.score);
        EXPECT_EQ(result.best_move, expected.root_move);
        EXPECT_EQ(result.depth, depth);
        // The limit sees the same count: exactly this many nodes are enough, one fewer is not.
        limits.nodes = expected.nodes;
        EXPECT_EQ(search(pos, limits, off).depth, depth);
        limits.nodes = expected.nodes - 1;
        EXPECT_EQ(search(pos, limits, off).depth, depth - 1);
      }
    }
  }
  EXPECT_GT(failed_low, 0) << "precondition";
  EXPECT_GT(failed_high, 0) << "precondition";
  EXPECT_GT(low_after_high, 0) << "precondition: an iteration fails on both sides";
  EXPECT_GT(high_after_low, 0) << "precondition: and in the other order too";
  EXPECT_GT(after_a_mate, 0) << "precondition: an iteration starts from a mate score";
}

// Positions in which the iteration at `depth` has to be repeated and then ends with another move
// than the iteration before.
struct RepeatedIteration {
  const ScoreChange* change;
  Evaluator evaluator;
};

std::vector<RepeatedIteration> repeated_iterations() {
  std::vector<RepeatedIteration> all;
  for (const ScoreChange& c : score_changes()) {
    if (c.best_move != BestMove::kChanges) continue;
    for (const Evaluator evaluator : kBothEvaluators) {
      if (c.material_only && evaluator != Evaluator::kMaterial) continue;
      all.push_back({&c, evaluator});
    }
  }
  return all;
}

// If the node limit stops a repeated search, the answer is that of the last completed iteration:
// its move, its score and its depth (D-044). After a fail high the move that failed high is known
// and probably better, but it belongs to an iteration that was not completed (D-018). After a fail
// low the score is known to be too high, and no better move is known. The limits come from
// CountingSearch: from the end of the first failed search, where the repeated one has no node left,
// to the last node but one of the iteration.
TEST(SearchAspiration, AnInterruptedRepeatedSearchLeavesTheLastCompletedIteration) {
  int high = 0;
  int low = 0;
  for (const RepeatedIteration& c : repeated_iterations()) {
    const int depth = c.change->depth;
    SCOPED_TRACE(std::string(c.change->why) + ": " + c.change->fen + ", " +
                 evaluator_name(c.evaluator));
    Position pos = parse(c.change->fen);
    CountingSearch counted(pos, c.evaluator, false, true);
    counted.run(depth);
    ASSERT_EQ(counted.iterations.size(), static_cast<std::size_t>(depth));
    const CountingSearch::Iteration& last = counted.iterations[static_cast<std::size_t>(depth - 2)];
    const auto failed = std::find_if(counted.failed.begin(), counted.failed.end(),
                                     [depth](const auto& f) { return f.depth == depth; });
    ASSERT_NE(failed, counted.failed.end()) << "precondition: the iteration is repeated";
    ASSERT_NE(counted.root_move, last.move) << "precondition: the iteration changes the move";
    if (failed->high) {
      ++high;
      ASSERT_NE(failed->move, last.move) << "precondition: another move failed high";
    } else {
      ++low;
    }
    const std::uint64_t end = counted.nodes - 1;
    ASSERT_GT(end, failed->end) << "precondition: the repeated search has nodes";
    const std::uint64_t step = std::max<std::uint64_t>(1, (end - failed->end) / 40);
    std::vector<std::uint64_t> node_limits = {end};
    for (std::uint64_t n = failed->end; n < end; n += step) node_limits.push_back(n);
    for (const std::uint64_t nodes : node_limits) {
      SCOPED_TRACE("node limit " + std::to_string(nodes));
      SearchLimits limits = depth_limit(depth, c.evaluator, kAspirationOn);
      limits.nodes = nodes;
      TranspositionTable off(0);
      const SearchResult result = search(pos, limits, off);
      EXPECT_EQ(result.best_move, last.move);
      EXPECT_EQ(result.score, last.score);
      EXPECT_EQ(result.depth, depth - 1);
      EXPECT_EQ(result.nodes, nodes);
    }
    // The last completed iteration is that of the plain search too.
    TranspositionTable off(0);
    expect_agrees(search(pos, depth_limit(depth - 1, c.evaluator, kAspirationOn), off),
                  PlainSearch(pos, {pos.key()}, c.evaluator).run(depth - 1));
  }
  EXPECT_GT(high, 0);
  EXPECT_GT(low, 0);
}

// The nodes of a failed search are spent, whatever the search was worth. With just enough of them
// for the failed searches the iteration is not completed and all of them are reported; once it is
// completed, its count holds them as well.
TEST(SearchAspiration, FailedSearchesCountTowardsTheNodeLimit) {
  int high = 0;
  int low = 0;
  for (const RepeatedIteration& c : repeated_iterations()) {
    const int depth = c.change->depth;
    SCOPED_TRACE(std::string(c.change->why) + ": " + c.change->fen + ", " +
                 evaluator_name(c.evaluator));
    Position pos = parse(c.change->fen);
    CountingSearch counted(pos, c.evaluator, false, true);
    counted.run(depth);
    std::uint64_t failed_nodes = 0;
    TranspositionTable off(0);
    for (const CountingSearch::FailedSearch& failed : counted.failed) {
      if (failed.depth != depth) continue;
      ++(failed.high ? high : low);
      ASSERT_GT(failed.end, failed.begin);
      failed_nodes += failed.end - failed.begin;
      SearchLimits limits = depth_limit(depth, c.evaluator, kAspirationOn);
      limits.nodes = failed.end;
      const SearchResult result = search(pos, limits, off);
      EXPECT_EQ(result.depth, depth - 1);
      EXPECT_EQ(result.nodes, failed.end);
    }
    ASSERT_GT(failed_nodes, 0U) << "precondition: the iteration is repeated";
    std::vector<std::uint64_t> reported;
    SearchLimits limits = depth_limit(depth, c.evaluator, kAspirationOn);
    limits.on_iteration = [&reported](const SearchResult& r) { reported.push_back(r.nodes); };
    const SearchResult result = search(pos, limits, off);
    ASSERT_EQ(reported.size(), static_cast<std::size_t>(depth));
    EXPECT_EQ(reported.back(), counted.nodes);
    EXPECT_EQ(reported.back(), result.nodes);
    // More than the failed searches alone, since one search has to succeed.
    EXPECT_GT(reported.back() - reported[reported.size() - 2], failed_nodes);
  }
  EXPECT_GT(high, 0);
  EXPECT_GT(low, 0);
}

// Searches that share a table. The expected values follow from the rules, as in the exact rows.

constexpr const char* kMateInTwo = "7k/8/8/8/8/8/R7/1R2K3 w - - 0 1";
constexpr const char* kRookEnding = "4k3/8/8/8/8/8/8/K2R4 w - - 0 1";
constexpr const char* kRookEndingClock98 = "4k3/8/8/8/8/8/8/K2R4 w - - 98 80";

int score_of(const char* fen, int depth, Evaluator evaluator, TranspositionTable& tt) {
  Position pos = parse(fen);
  return search(pos, depth_limit(depth, evaluator), tt).score;
}

// For the rows whose values were worked out by hand from material values.
int material_score_of(const char* fen, int depth, TranspositionTable& tt) {
  return score_of(fen, depth, Evaluator::kMaterial, tt);
}

// The mate is out of reach of a new search at depth 2, which counts two rooks.
TEST(SearchTable, ADeeperEntryIsUsed) {
  TranspositionTable tt(1);
  EXPECT_EQ(material_score_of(kMateInTwo, 2, tt), 1000);
  tt.clear();
  EXPECT_EQ(material_score_of(kMateInTwo, 3, tt), kMate - 3);
  EXPECT_EQ(material_score_of(kMateInTwo, 2, tt), kMate - 3);
}

// The mated side is searched first, as a root. One ply deeper in the next search, the same mate is
// one ply further from the root.
TEST(SearchTable, AMateIsCountedFromTheNewRoot) {
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    TranspositionTable tt(1);
    EXPECT_EQ(score_of("7k/R7/8/8/8/8/8/1R2K3 b - - 0 1", 2, evaluator, tt), -(kMate - 2));
    EXPECT_EQ(score_of(kMateInTwo, 2, evaluator, tt), kMate - 3);
  }
}

// Every line of two plies reaches clock 100, but the entries say that the rook wins.
TEST(SearchTable, AnEntryDoesNotHideTheFiftyMoveRule) {
  TranspositionTable tt(1);
  EXPECT_EQ(material_score_of(kRookEnding, 4, tt), 500);
  EXPECT_EQ(material_score_of(kRookEndingClock98, 2, tt), kDraw);
}

TEST(SearchTable, AFiftyMoveDrawIsNotStored) {
  TranspositionTable tt(1);
  EXPECT_EQ(material_score_of(kRookEndingClock98, 5, tt), kDraw);
  EXPECT_EQ(material_score_of(kRookEnding, 2, tt), 500);
}

// A mate in the table can be further away than the entry is deep. White is to win at ply 61, which
// the 50-move rule prevents if the clock already stands at 50.
TEST(SearchTable, AnEntryWithAMateBeyondTheFiftyMoveRuleIsNotUsed) {
  const auto score_at_clock = [](const char* fen, Evaluator evaluator) {
    Position pos = parse(fen);
    TranspositionTable tt(1);
    MoveList moves;
    pos.legal_moves(moves);
    for (const Move move : moves) {
      pos.make(move);
      tt.store(pos.key(), 1, 5, -(kMate - 61), Bound::kExact, Move(Move::NO_MOVE));
      pos.unmake();
    }
    return search(pos, depth_limit(2, evaluator), tt).score;
  };
  for (const Evaluator evaluator : kBothEvaluators) {
    EXPECT_EQ(score_at_clock(kRookEnding, evaluator), kMate - 61) << evaluator_name(evaluator);
  }
  EXPECT_EQ(score_at_clock("4k3/8/8/8/8/8/8/K2R4 w - - 50 80", Evaluator::kMaterial), 500);
}

// With PVS a table entry can make the zero-window search of a move fail high although the search
// with the full window then does not confirm it. Rd8+ loses the rook to Kxd8, a draw. Its entry,
// an upper bound of -600 for Black, is wrong on purpose: it answers the scout, whose window lies
// above it, but not the second search, whose window is open below. Neither the score nor the root
// move may come from the scout.
TEST(SearchTable, AScoutThatIsNotConfirmedChoosesNoMove) {
  Position pos = parse(kRookEnding);
  const std::optional<Move> blunder = pos.parse_uci("d1d8");
  ASSERT_TRUE(blunder.has_value());
  TranspositionTable tt(1);
  pos.make(*blunder);
  tt.store(pos.key(), 1, 1, -600, Bound::kUpper, Move(Move::NO_MOVE));
  pos.unmake();
  const SearchResult result =
      search(pos,
             depth_limit(2, Evaluator::kMaterial,
                         {.pvs = true, .null_move = false, .lmr = false, .aspiration = false}),
             tt);
  EXPECT_EQ(result.score, 500);
  EXPECT_NE(result.best_move, *blunder);
}

// Ke8 reaches the position of the first search for the third time.
TEST(SearchTable, AnEntryDoesNotHideAThirdOccurrence) {
  TranspositionTable tt(1);
  EXPECT_EQ(material_score_of(kRookEnding, 3, tt), 500);
  Position pos = parse(kRookEnding, {"d1d2", "e8e7", "d2d1", "e7e8", "d1d2", "e8e7", "d2d1"});
  const SearchResult result = search(pos, depth_limit(2, Evaluator::kMaterial), tt);
  EXPECT_EQ(result.score, kDraw);
  EXPECT_EQ(Position::to_uci(result.best_move), "e7e8");
}

// Qe8+ Kh7 Qh5+ Kg8 returns to the root, whose own entry from the previous iteration is deep
// enough for a cutoff there. That would hide the draw, one ply further on, at every depth. At
// least a draw, because White can force the repetition whatever the evaluation says.
TEST(SearchTable, TheEntryOfTheRootDoesNotHideAPerpetualCheck) {
  for (const Evaluator evaluator : kBothEvaluators) {
    TranspositionTable tt(1);
    EXPECT_GE(score_of("6k1/6p1/8/7Q/8/8/rr6/6K1 w - - 0 1", 7, evaluator, tt), kDraw)
        << evaluator_name(evaluator);
  }
}

// The root has occurred once before, so after Qe8+ Kh7 Qh5+ Kg8 it is a draw at once. That score
// belongs to this game only. In the second search Kg8, the only legal move, reaches the same
// position for the first time, and one more ply shows only that Black is 200 ahead.
TEST(SearchTable, AScoreThatDependsOnTheHistoryIsNotStored) {
  TranspositionTable tt(1);
  Position repeated = parse("6k1/6p1/8/7Q/8/8/rr6/6K1 w - - 0 1", {"h5e8", "g8h7", "e8h5", "h7g8"});
  EXPECT_EQ(search(repeated, depth_limit(4, Evaluator::kMaterial), tt).score, kDraw);
  EXPECT_EQ(material_score_of("8/6pk/8/7Q/8/8/rr6/6K1 b - - 0 1", 2, tt), 200);
}

// The search must advance the generation itself. Its own entry for the root is then newer than the
// deeper ones that were there before, and a later store in the same bucket takes one of those.
TEST(SearchTable, EverySearchStartsANewGeneration) {
  Position pos = parse(kRookEnding);
  // Differs from the root's key only in the high bits, so it falls into the same bucket.
  const auto neighbour = [&pos](std::uint64_t i) { return pos.key() ^ (i << 40); };
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    TranspositionTable tt(1);
    for (std::uint64_t i = 1; i <= 4; ++i) {
      tt.store(neighbour(i), 0, 9, 0, Bound::kExact, Move(Move::NO_MOVE));
    }
    search(pos, depth_limit(1, evaluator), tt);
    ASSERT_TRUE(tt.probe(pos.key(), 0).has_value());
    tt.store(neighbour(5), 0, 1, 0, Bound::kExact, Move(Move::NO_MOVE));
    EXPECT_TRUE(tt.probe(pos.key(), 0).has_value());
  }
}

TEST(SearchTable, TableDoesNotChangeTheScore) {
  std::vector<ComparedCase> cases = compared_cases();
  cases.push_back({"four knights",
                   "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
                   {},
                   4});
  cases.push_back({"queen's gambit",
                   "rnbqkb1r/pp3ppp/4pn2/2pp4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 6",
                   {},
                   4});
  cases.push_back(
      {"CPW position 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", {}, 4});
  // In these an upper or lower bound taken for an exact score, or for the other bound, changes the
  // result. In most positions it happens not to, since many lines share one material balance.
  for (const char* fen : {"8/8/7k/8/8/2p5/8/5K2 w - - 0 30", "4R3/8/5k2/3p4/8/8/3K4/7n w - - 12 21",
                          "2r1r1k1/p3qpB1/2Bpp3/3nQ1p1/Ppp5/2N5/1PPRKPPP/4N2R b - - 4 16"}) {
    cases.push_back({"bounds", fen, {}, 4});
  }
  TranspositionTable off(0);
  TranspositionTable tt(1);
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const ComparedCase& c : cases) {
      SCOPED_TRACE(std::string(c.why) + ": " + c.fen);
      Position pos = parse(c.fen, c.history);
      // One expected score for all feature sets: that of the search without features or table.
      const int expected = search(pos, depth_limit(kExactTableDepth, evaluator), off).score;
      for (const FeatureSet& set : kExactFeatureSets) {
        SCOPED_TRACE(set.name);
        const SearchLimits limits = depth_limit(kExactTableDepth, evaluator, set.features);
        EXPECT_EQ(search(pos, limits, off).score, expected) << "table off";
        tt.clear();
        EXPECT_EQ(search(pos, limits, tt).score, expected) << "cleared table";
        const SearchResult again = search(pos, limits, tt);
        EXPECT_EQ(again.score, expected) << "filled table";
        EXPECT_TRUE(pos.parse_uci(Position::to_uci(again.best_move)).has_value());
      }
    }
  }
}

// Rule B as docs/decisions.md D-018 states it: a score may pass through the table only while the
// halfmove clock plus its reach stays below 90. The test pins that boundary; the size of the margin
// itself rests on design reasoning (evasions in quiescence) and is not measured here.
TEST(SearchTable, TheClockMarginIsNinety) {
  const auto rook_ending = [](int clock) {
    return "4k3/8/8/8/8/8/8/K2R4 w - - " + std::to_string(clock) + " 80";
  };
  // Use. Every child of the root gets an exact entry of depth 1 that says -123, so the root scores
  // 123 if the entries are used. A child has clock c + 1 and reach 1, so it is used while
  // c + 2 < 90. Otherwise the search finds the real value: a safe rook move, any king move, and
  // White keeps the rook, 500 by material.
  const auto score_with_child_entries = [&rook_ending](int clock) {
    Position pos = parse(rook_ending(clock).c_str());
    TranspositionTable tt(1);
    MoveList moves;
    pos.legal_moves(moves);
    for (const Move move : moves) {
      pos.make(move);
      tt.store(pos.key(), 1, 1, -123, Bound::kExact, Move(Move::NO_MOVE));
      pos.unmake();
    }
    return search(pos, depth_limit(2, Evaluator::kMaterial), tt).score;
  };
  EXPECT_EQ(score_with_child_entries(87), 123);
  EXPECT_EQ(score_with_child_entries(88), 500);

  // Store. The root's own result, depth 1, is stored while c + 1 < 90.
  const auto root_is_stored = [&rook_ending](int clock) {
    Position pos = parse(rook_ending(clock).c_str());
    TranspositionTable tt(1);
    search(pos, depth_limit(1, Evaluator::kMaterial), tt);
    return tt.probe(pos.key(), 0).has_value();
  };
  EXPECT_TRUE(root_is_stored(88));
  EXPECT_FALSE(root_is_stored(89));
}

// With an upper bound every move only failed low, and the highest of those scores does not tell
// which move is best, so no move is stored. Each position two plies from the root is searched once
// at depth 1 in the last iteration, and no earlier iteration stores it, so its entry holds just
// that result.
TEST(SearchTable, AFailLowStoresNoMove) {
  Position pos = parse("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");
  TranspositionTable tt(1);
  search(pos, depth_limit(3, Evaluator::kHce), tt);
  int upper_bounds = 0;
  MoveList moves;
  pos.legal_moves(moves);
  for (const Move first : moves) {
    pos.make(first);
    MoveList replies;
    pos.legal_moves(replies);
    for (const Move reply : replies) {
      pos.make(reply);
      const std::optional<TTHit> hit = tt.probe(pos.key(), 2);
      if (hit.has_value() && hit->depth == 1 && hit->bound == Bound::kUpper) {
        ++upper_bounds;
        EXPECT_EQ(hit->move, Move(Move::NO_MOVE))
            << Position::to_uci(first) << " " << Position::to_uci(reply);
      }
      pos.unmake();
    }
    pos.unmake();
  }
  EXPECT_GT(upper_bounds, 0);
}

// An interrupted search returns dummy scores while it unwinds. None may reach the table.
TEST(SearchTable, InterruptedSearchLeavesNoWrongEntries) {
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    for (const FeatureSet& set : kExactFeatureSets) {
      SCOPED_TRACE(set.name);
      const SearchLimits full = depth_limit(kExactTableDepth, evaluator, set.features);
      for (const char* fen :
           {"8/8/3k4/3p4/8/3P4/3K1P2/8 w - - 0 1", "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1",
            "8/P6k/8/8/8/8/p6K/8 w - - 0 1"}) {
        SCOPED_TRACE(fen);
        Position pos = parse(fen);
        TranspositionTable tt(1);
        const SearchResult cold = search(pos, full, tt);
        ASSERT_GT(cold.nodes, 100U);
        for (std::uint64_t nodes = 1; nodes <= cold.nodes && !HasFailure(); ++nodes) {
          SCOPED_TRACE("node limit " + std::to_string(nodes));
          tt.clear();
          SearchLimits limits = full;
          limits.nodes = nodes;
          search(pos, limits, tt);
          EXPECT_EQ(search(pos, full, tt).score, cold.score);
        }
      }
    }
  }
}

// Two positions with the same key would hand each other their moves. The stored depth is 0, so that
// only the move can be used.
TEST(SearchTable, IllegalTableMoveIsIgnored) {
  // No position has a piece on a4 or can move one to h5.
  const Move illegal = Move::make(Square::SQ_A4, Square::SQ_H5);
  for (const auto& [fen, evaluator] :
       {std::pair{"8/8/3k4/3p4/8/3P4/3K1P2/8 w - - 0 1", Evaluator::kMaterial},
        std::pair{kRookEnding, Evaluator::kMaterial},
        std::pair{"8/8/3k4/3p4/8/3P4/3K1P2/8 w - - 0 1", Evaluator::kHce},
        std::pair{kRookEnding, Evaluator::kHce}}) {
    SCOPED_TRACE(std::string(fen) + ", " + evaluator_name(evaluator));
    Position pos = parse(fen);
    TranspositionTable tt(1);
    const SearchResult cold = search(pos, depth_limit(3, evaluator), tt);
    tt.clear();
    MoveList moves;
    pos.legal_moves(moves);
    tt.store(pos.key(), 0, 0, 0, Bound::kExact, illegal);
    for (const Move move : moves) {
      ASSERT_NE(move, illegal);
      pos.make(move);
      tt.store(pos.key(), 1, 0, 0, Bound::kExact, illegal);
      pos.unmake();
    }
    const SearchResult result = search(pos, depth_limit(3, evaluator), tt);
    EXPECT_EQ(result.best_move, cold.best_move);
    EXPECT_EQ(result.score, cold.score);
    EXPECT_EQ(result.nodes, cold.nodes);
  }
}

// Only the kings can move in this locked pawn ending, so most lines meet again.
TEST(SearchTable, TableSavesNodes) {
  Position pos = parse("8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1");
  for (const Evaluator evaluator : kBothEvaluators) {
    TranspositionTable off(0);
    TranspositionTable tt(1);
    EXPECT_LT(search(pos, depth_limit(8, evaluator), tt).nodes,
              search(pos, depth_limit(8, evaluator), off).nodes)
        << evaluator_name(evaluator);
  }
}

// The UCI loop prints one `info` line per completed depth from this callback (D-021).
TEST(SearchCallback, OncePerCompletedDepthInOrder) {
  constexpr const char* kFen =
      "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    Position pos = parse(kFen);
    TranspositionTable tt(1);
    std::vector<SearchResult> calls;
    SearchLimits limits = depth_limit(4, evaluator);
    limits.on_iteration = [&calls](const SearchResult& r) { calls.push_back(r); };
    const SearchResult result = search(pos, limits, tt);
    ASSERT_EQ(calls.size(), 4U);
    std::uint64_t previous_nodes = 0;
    for (std::size_t i = 0; i < calls.size(); ++i) {
      EXPECT_EQ(calls[i].depth, static_cast<int>(i) + 1);
      EXPECT_NE(calls[i].best_move, Move(Move::NO_MOVE));
      // The node count so far, which grows with every iteration.
      EXPECT_GT(calls[i].nodes, previous_nodes);
      previous_nodes = calls[i].nodes;
    }
    EXPECT_EQ(calls.back().best_move, result.best_move);
    EXPECT_EQ(calls.back().score, result.score);
    EXPECT_EQ(calls.back().depth, result.depth);
    EXPECT_EQ(calls.back().nodes, result.nodes);
  }
}

// A search that ends early on a mate reports its last depth too.
TEST(SearchCallback, ReportsTheDepthThatEndsOnAMate) {
  Position pos = parse("7k/8/8/8/8/8/R7/1R2K3 w - - 0 1");
  TranspositionTable tt(1);
  std::vector<SearchResult> calls;
  SearchLimits limits = depth_limit(10, Evaluator::kHce);
  limits.on_iteration = [&calls](const SearchResult& r) { calls.push_back(r); };
  const SearchResult result = search(pos, limits, tt);
  EXPECT_EQ(result.depth, 3);
  ASSERT_EQ(calls.size(), 3U);
  EXPECT_EQ(calls.back().score, kMate - 3);
}

// An interrupted iteration is discarded (D-015), so it is not reported either.
TEST(SearchCallback, NotCalledForAnInterruptedIteration) {
  Position pos = Position::startpos();
  TranspositionTable tt(1);
  for (const std::uint64_t node_limit : {1ULL, 25ULL, 400ULL, 5000ULL}) {
    SCOPED_TRACE(node_limit);
    tt.clear();
    std::vector<SearchResult> calls;
    SearchLimits limits = depth_limit(kMaxDepth, Evaluator::kHce);
    limits.nodes = node_limit;
    limits.on_iteration = [&calls](const SearchResult& r) { calls.push_back(r); };
    const SearchResult result = search(pos, limits, tt);
    EXPECT_EQ(calls.size(), static_cast<std::size_t>(result.depth));
    if (!calls.empty()) {
      EXPECT_EQ(calls.back().depth, result.depth);
      EXPECT_LE(calls.back().nodes, result.nodes);
    }
  }
}

// The callback runs outside the node loop: with or without it, the search is the same.
TEST(SearchCallback, DoesNotChangeTheSearch) {
  for (const Evaluator evaluator : kBothEvaluators) {
    SCOPED_TRACE(evaluator_name(evaluator));
    Position pos = Position::startpos();
    TranspositionTable plain_tt(1);
    TranspositionTable callback_tt(1);
    const SearchResult plain = search(pos, depth_limit(5, evaluator), plain_tt);
    SearchLimits limits = depth_limit(5, evaluator);
    int calls = 0;
    limits.on_iteration = [&calls](const SearchResult&) { ++calls; };
    const SearchResult with = search(pos, limits, callback_tt);
    EXPECT_EQ(calls, 5);
    EXPECT_EQ(with.nodes, plain.nodes);
    EXPECT_EQ(with.score, plain.score);
    EXPECT_EQ(with.best_move, plain.best_move);
  }
}

}  // namespace
}  // namespace engine
