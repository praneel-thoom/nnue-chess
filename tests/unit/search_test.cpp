// Search results in positions whose value is known, and agreement with a plain negamax.
#include "search/search.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "board/position.hpp"
#include "eval/material.hpp"
#include "search/score.hpp"

namespace engine {
namespace {

SearchLimits depth_limit(int depth) {
  SearchLimits limits;
  limits.depth = depth;
  return limits;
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

void run_exact(const ExactCase& c) {
  SCOPED_TRACE(std::string(c.why) + ": " + c.fen);
  auto pos = Position::from_fen(c.fen);
  ASSERT_TRUE(pos.has_value());
  for (const char* text : c.history) {
    const auto move = pos->parse_uci(text);
    ASSERT_TRUE(move.has_value()) << text;
    pos->make(*move);
  }
  const SearchResult result = search(*pos, depth_limit(c.depth));
  EXPECT_EQ(result.score, c.score);
  ASSERT_NE(result.best_move, Move(Move::NO_MOVE));
  const std::string best = Position::to_uci(result.best_move);
  EXPECT_TRUE(pos->parse_uci(best).has_value()) << best << " is not legal";
  if (c.move != nullptr) {
    EXPECT_EQ(best, c.move);
  }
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
  for (const ExactCase& c : cases) run_exact(c);
}

// Quiescence finds this mate already at depth 1: Re8+ forces Nf8, and Rxf8 is mate because the
// bishop guards f8. The search must still go on to depth 3, where all lines of that length have
// been seen, and must stop there although the limit is higher.
TEST(SearchExact, StopsOnceNoShorterMateIsPossible) {
  auto pos = Position::from_fen("6k1/5ppp/6n1/8/1B6/8/8/K3R3 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  const SearchResult first = search(*pos, depth_limit(1));
  EXPECT_EQ(first.score, kMate - 3);
  EXPECT_EQ(first.depth, 1);
  const SearchResult last = search(*pos, depth_limit(5));
  EXPECT_EQ(last.score, kMate - 3);
  EXPECT_EQ(Position::to_uci(last.best_move), "e1e8");
  EXPECT_EQ(last.depth, 3);
}

// The same rule for the side that is being mated, whose score is negative.
TEST(SearchExact, StopsOnceTheLossIsCertain) {
  auto pos = Position::from_fen("7k/R7/8/8/8/8/8/1R2K3 b - - 0 1");
  ASSERT_TRUE(pos.has_value());
  const SearchResult result = search(*pos, depth_limit(5));
  EXPECT_EQ(result.score, -(kMate - 2));
  EXPECT_EQ(result.depth, 2);
}

TEST(SearchExact, NoLegalMoveAtTheRoot) {
  auto mated = Position::from_fen("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1");
  ASSERT_TRUE(mated.has_value());
  const SearchResult lost = search(*mated, depth_limit(3));
  EXPECT_EQ(lost.best_move, Move(Move::NO_MOVE));
  EXPECT_EQ(lost.score, -kMate);

  auto stalemated = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
  ASSERT_TRUE(stalemated.has_value());
  const SearchResult drawn = search(*stalemated, depth_limit(3));
  EXPECT_EQ(drawn.best_move, Move(Move::NO_MOVE));
  EXPECT_EQ(drawn.score, kDraw);
}

// Quiescence does not look for stalemate, so at depth 1 protecting the pawn still seems to keep
// it. At depth 2 the main search sees that the move is stalemate.
TEST(SearchExact, Stalemate) {
  constexpr const char* kFen = "k7/P7/2K5/8/8/8/8/8 w - - 0 1";
  run_exact({"stalemate at the horizon", kFen, {}, 1, "c6b6", 100});
  run_exact({"stalemate in the main search", kFen, {}, 2, nullptr, kDraw});
}

TEST(SearchExact, FiftyMoveRule) {
  constexpr const char* kFen = "4k3/8/8/8/8/8/8/K2R4 w - - 99 80";
  run_exact({"every move reaches clock 100", kFen, {}, 1, nullptr, kDraw});

  // The only legal move is Bf1, which gives check at clock 100. Black could answer Rxf1 mate, but
  // the game is already drawn. Quiescence sees this node at depth 1 and the main search at depth 2.
  constexpr const char* kOnlyMove = "8/8/8/1k6/8/7B/r7/r6K w - - 99 80";
  run_exact({"in check at clock 100, quiescence", kOnlyMove, {}, 1, "h3f1", kDraw});
  run_exact({"in check at clock 100, main search", kOnlyMove, {}, 2, "h3f1", kDraw});
}

// Kh8 is the only move that does not reset the clock, and Re8 then mates on the hundredth ply. If
// the main search took that for a draw, Kh8 would look better than any pawn move, after which
// White keeps at least the present material: 500 + 330 against 300.
TEST(SearchExact, MateOnTheHundredthPlyInsideTheMainSearch) {
  auto pos = Position::from_fen("6k1/5ppp/8/8/1B6/8/8/K3R3 b - - 98 80");
  ASSERT_TRUE(pos.has_value());
  const SearchResult result = search(*pos, depth_limit(3));
  EXPECT_LE(result.score, -530);
  EXPECT_NE(Position::to_uci(result.best_move), "g8h8");
}

TEST(SearchExact, InsufficientMaterial) {
  constexpr const char* kFen = "4k3/8/8/8/8/8/8/4KN2 w - - 0 1";
  run_exact({"a knight is worth nothing", kFen, {}, 1, nullptr, kDraw});
  run_exact({"a knight is worth nothing", kFen, {}, 2, nullptr, kDraw});
}

TEST(SearchExact, Repetition) {
  constexpr const char* kRook = "4k3/8/8/8/8/8/8/K2R4 w - - 0 1";
  constexpr const char* kPerpetual = "6k1/6p1/8/7Q/8/8/rr6/6K1 w - - 0 1";
  const std::vector<const char*> once = {"d1d2", "e8e7", "d2d1"};
  const std::vector<const char*> twice = {"d1d2", "e8e7", "d2d1", "e7e8", "d1d2", "e8e7", "d2d1"};
  run_exact({"second occurrence, first before the root", kRook, once, 1, nullptr, -500});
  run_exact({"third occurrence", kRook, twice, 1, "e7e8", kDraw});

  // Qe8+ Kh7 Qh5+ Kg8 is back at the root after 4 plies, which is not a draw yet. A fifth ply,
  // Qe8+, repeats a position from inside the search.
  auto pos = Position::from_fen(kPerpetual);
  ASSERT_TRUE(pos.has_value());
  EXPECT_LT(search(*pos, depth_limit(4)).score, 0);
  run_exact({"perpetual check", kPerpetual, {}, 5, nullptr, kDraw});
}

TEST(SearchExact, QuiescenceSeesTheRecapture) {
  auto pos = Position::from_fen("4k3/8/3p4/4p3/8/8/8/K3Q3 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  const SearchResult result = search(*pos, depth_limit(1));
  EXPECT_EQ(result.score, 700);
  EXPECT_NE(Position::to_uci(result.best_move), "e1e5");
}

// The pawn reaches b7 inside the main search and promotes on an empty square in quiescence.
TEST(SearchExact, QuiescenceSeesTheQuietPromotion) {
  run_exact({"quiet promotion", "8/8/1P6/8/7k/8/8/K7 w - - 0 1", {}, 2, "b6b7", 900});
}

// Plain negamax: the same rules as the engine, but every move of every node is searched and
// nothing is ever cut off. It also tracks repetitions itself, by counting equal keys in the whole
// history, instead of using Position::is_repetition, and picks the quiescence moves from the full
// list of legal moves.
class PlainSearch {
 public:
  // `keys` holds the key of every position of the game, the current one last.
  PlainSearch(Position& pos, std::vector<std::uint64_t> keys)
      : pos_(pos), keys_(std::move(keys)), root_(keys_.size() - 1) {}

  // The position must have a legal move.
  SearchResult run(int depth) {
    SearchResult result;
    result.score = -kInfinity;
    result.depth = depth;
    nodes_ = 1;
    MoveList moves;
    pos_.legal_moves(moves);
    for (const Move move : moves) {
      const int score = after(move, [&] { return -main_search(depth - 1, 1); });
      if (score > result.score) {
        result.score = score;
        result.best_move = move;
      }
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
    if (ply >= kMaxPly) return evaluate_material(pos_);
    MoveList moves;
    pos_.legal_moves(moves);
    const bool in_check = pos_.in_check();
    if (in_check && moves.empty()) return -(kMate - ply);
    if (pos_.halfmove_clock() >= 100) return kDraw;
    int best = in_check ? -kInfinity : evaluate_material(pos_);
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
  std::uint64_t nodes_ = 0;
};

struct ComparedCase {
  const char* why;
  const char* fen;
  std::vector<const char*> history;
  int max_depth;
};

// Alpha-beta may only skip work, never change the answer. The engine keeps the first of equal
// moves and so does the plain search, so the moves must agree too.
TEST(SearchProperty, EqualsPlainNegamax) {
  constexpr const char* kRook = "4k3/8/8/8/8/8/8/K2R4 w - - 0 1";
  const std::vector<const char*> once = {"d1d2", "e8e7", "d2d1"};
  const std::vector<const char*> twice = {"d1d2", "e8e7", "d2d1", "e7e8", "d1d2", "e8e7", "d2d1"};
  const std::vector<ComparedCase> cases = {
      {"start position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", {}, 2},
      {"CPW position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", {}, 3},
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
  std::uint64_t plain_nodes = 0;
  std::uint64_t nodes = 0;
  for (const ComparedCase& c : cases) {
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
      const SearchResult expected = PlainSearch(*pos, keys).run(depth);
      const SearchResult result = search(*pos, depth_limit(depth));
      EXPECT_EQ(result.score, expected.score);
      EXPECT_EQ(Position::to_uci(result.best_move), Position::to_uci(expected.best_move));
      plain_nodes += expected.nodes;
      nodes += result.nodes;
    }
  }
  // A search that never cuts off gives the right answers too. The engine also counts the nodes of
  // all shallower iterations, so without cutoffs its total would be the larger one.
  EXPECT_LT(nodes, plain_nodes);
}

// A lost cutoff changes no score, so only the node count shows it. The main search and quiescence
// each have their own cutoff, and each case depends mostly on one of them. The limits lie
// between the counts with and without the cutoff, with room for small changes of move order. A
// larger change of the order or the evaluation can call for new limits. They are passed as node
// limits, so that a failing search ends early.
TEST(SearchProperty, CutoffsKeepTheTreeSmall) {
  struct Case {
    const char* why;
    const char* fen;
    int depth;
    std::uint64_t max_nodes;
  };
  const std::vector<Case> cases = {
      {"main search", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 20000},
      // Depth 1 leaves the main search nothing to cut, and there are many captures.
      {"quiescence", "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1,
       30000},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.why);
    auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    SearchLimits limits = depth_limit(c.depth);
    limits.nodes = c.max_nodes;
    EXPECT_EQ(search(*pos, limits).depth, c.depth);
  }
}

TEST(SearchProperty, IsDeterministicAndRestoresThePosition) {
  for (const char* fen : {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                          "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"}) {
    SCOPED_TRACE(fen);
    auto pos = Position::from_fen(fen);
    ASSERT_TRUE(pos.has_value());
    const chess::Board before = pos->raw();
    const SearchResult first = search(*pos, depth_limit(4));
    EXPECT_TRUE(pos->raw().fullyEquals(before));
    const SearchResult second = search(*pos, depth_limit(4));
    EXPECT_TRUE(pos->raw().fullyEquals(before));
    EXPECT_EQ(first.depth, 4);
    EXPECT_GT(first.nodes, 0U);
    EXPECT_EQ(first.best_move, second.best_move);
    EXPECT_EQ(first.score, second.score);
    EXPECT_EQ(first.depth, second.depth);
    EXPECT_EQ(first.nodes, second.nodes);
  }
}

TEST(SearchProperty, BareKingsReachTheMaximumDepth) {
  auto pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  const SearchResult result = search(*pos, depth_limit(kMaxDepth));
  EXPECT_EQ(result.depth, kMaxDepth);
  EXPECT_EQ(result.score, kDraw);
}

}  // namespace
}  // namespace engine
