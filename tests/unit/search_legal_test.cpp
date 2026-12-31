// INV-S3: the search returns a legal move whenever one exists, wherever it is interrupted.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "board/position.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "support/random_games.hpp"

namespace engine {
namespace {

SearchLimits node_limit(std::uint64_t nodes, SearchFeatures features = {}) {
  SearchLimits limits;
  limits.nodes = nodes;
  limits.features = features;
  return limits;
}

bool is_legal(const Position& pos, Move move) {
  MoveList moves;
  pos.legal_moves(moves);
  for (const Move legal : moves) {
    if (legal == move) return true;
  }
  return false;
}

// The node limits tried are 1 to this. The tests below check that the search they are about ends
// within it; the largest of those needs 1257 nodes.
constexpr std::uint64_t kMaxNodes = 1500;

void expect_legal_at_every_node_limit(SearchFeatures features,
                                      const std::vector<const char*>& more_fens = {}) {
  std::vector<const char*> fens = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      // In check.
      "4k3/8/8/8/8/8/4r3/4K2R w - - 0 1",
  };
  fens.insert(fens.end(), more_fens.begin(), more_fens.end());
  for (const char* fen : fens) {
    SCOPED_TRACE(fen);
    auto pos = Position::from_fen(fen);
    ASSERT_TRUE(pos.has_value());
    const chess::Board before = pos->raw();
    TranspositionTable tt(1);
    std::map<int, SearchResult> by_depth;
    for (std::uint64_t nodes = 1; nodes <= kMaxNodes && !::testing::Test::HasFailure(); ++nodes) {
      SCOPED_TRACE("node limit " + std::to_string(nodes));
      tt.clear();
      const SearchResult result = search(*pos, node_limit(nodes, features), tt);
      EXPECT_TRUE(is_legal(*pos, result.best_move));
      EXPECT_LE(result.nodes, nodes);
      EXPECT_TRUE(pos->raw().fullyEquals(before));
      if (result.depth == 0) continue;
      // An interrupted iteration must leave no trace in the answer.
      if (!by_depth.contains(result.depth)) {
        SearchLimits limits;
        limits.depth = result.depth;
        limits.features = features;
        tt.clear();
        by_depth[result.depth] = search(*pos, limits, tt);
      }
      const SearchResult& complete = by_depth[result.depth];
      EXPECT_EQ(result.best_move, complete.best_move);
      EXPECT_EQ(result.score, complete.score);
      EXPECT_EQ(result.depth, complete.depth);
    }
    EXPECT_GE(by_depth.size(), 2U) << "too few depths were completed to compare anything";

    // Once more with the entries of all earlier searches, interrupted ones included. The answer
    // then depends on them, so there is nothing to compare it with.
    for (std::uint64_t nodes = 1; nodes <= kMaxNodes && !::testing::Test::HasFailure(); ++nodes) {
      SCOPED_TRACE("filled table, node limit " + std::to_string(nodes));
      const SearchResult result = search(*pos, node_limit(nodes, features), tt);
      EXPECT_TRUE(is_legal(*pos, result.best_move));
      EXPECT_LE(result.nodes, nodes);
      EXPECT_TRUE(pos->raw().fullyEquals(before));
    }
  }
}

// Every limit in turn interrupts the search at every node of a small tree.
TEST(SearchLegal, EveryNodeLimit) {
  expect_legal_at_every_node_limit(
      {.pvs = false, .null_move = false, .lmr = false, .aspiration = false});
}

// The limit then also falls between the two searches of one move, and inside the second one.
TEST(SearchLegal, EveryNodeLimitWithPvs) {
  expect_legal_at_every_node_limit(
      {.pvs = true, .null_move = false, .lmr = false, .aspiration = false});
}

// And inside the search after a pass, which must be taken back as well. Null move pruning acts only
// from depth 3 below the root, so first check that it does within the limits tried.
TEST(SearchLegal, EveryNodeLimitWithNullMove) {
  constexpr SearchFeatures kOn = {
      .pvs = true, .null_move = true, .lmr = false, .aspiration = false};
  auto pos = Position::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  const auto nodes_at_depth_4 = [&pos](SearchFeatures features) {
    TranspositionTable tt(1);
    SearchLimits limits;
    limits.depth = 4;
    limits.features = features;
    return search(*pos, limits, tt).nodes;
  };
  const std::uint64_t on = nodes_at_depth_4(kOn);
  ASSERT_NE(on,
            nodes_at_depth_4({.pvs = true, .null_move = false, .lmr = false, .aspiration = false}));
  ASSERT_LE(on, kMaxNodes);
  expect_legal_at_every_node_limit(kOn);
}

// And inside a reduced search or the ones that repeat it, of which a move can have up to three in a
// row. In the knight ending a reduced move is searched again within the limits tried; as for null
// move pruning, first check that reductions change the search there.
TEST(SearchLegal, EveryNodeLimitWithLmr) {
  constexpr SearchFeatures kOn = {.pvs = true, .null_move = true, .lmr = true, .aspiration = false};
  constexpr const char* kKnightEnding = "4k3/8/8/8/8/8/4P3/4K1N1 w - - 0 1";
  auto pos = Position::from_fen(kKnightEnding);
  ASSERT_TRUE(pos.has_value());
  const auto nodes_at_depth_5 = [&pos](SearchFeatures features) {
    TranspositionTable tt(1);
    SearchLimits limits;
    limits.depth = 5;
    limits.features = features;
    return search(*pos, limits, tt).nodes;
  };
  const std::uint64_t on = nodes_at_depth_5(kOn);
  ASSERT_NE(on,
            nodes_at_depth_5({.pvs = true, .null_move = true, .lmr = false, .aspiration = false}));
  ASSERT_LE(on, kMaxNodes);
  expect_legal_at_every_node_limit(kOn, {kKnightEnding});
}

// And inside the searches that repeat an iteration whose score left its aspiration window. The
// first depth with such a window is 4. First check that its score lies outside the window of 30
// around the score before, so that the iteration was repeated, and that it ends within the limits
// tried.
TEST(SearchLegal, EveryNodeLimitWithAspiration) {
  struct Case {
    const char* fen;
    bool rises;
  };
  constexpr Case kCases[] = {{"1k6/1P6/8/P7/8/8/5KP1/8 b - - 0 1", true},
                             {"1B6/8/8/5pP1/8/K3rp2/8/k7 w - - 0 1", false}};
  for (const SearchFeatures features :
       {SearchFeatures{.pvs = false, .null_move = false, .lmr = false, .aspiration = true},
        SearchFeatures{.pvs = true, .null_move = true, .lmr = true, .aspiration = true}}) {
    SCOPED_TRACE(features.pvs ? "everything on" : "aspiration alone");
    std::vector<const char*> fens;
    for (const Case& c : kCases) {
      SCOPED_TRACE(c.fen);
      auto pos = Position::from_fen(c.fen);
      ASSERT_TRUE(pos.has_value());
      SearchLimits limits;
      limits.features = features;
      limits.depth = 3;
      TranspositionTable tt(1);
      const int before = search(*pos, limits, tt).score;
      limits.depth = 4;
      tt.clear();
      const SearchResult after = search(*pos, limits, tt);
      ASSERT_GE(c.rises ? after.score - before : before - after.score, 30);
      ASSERT_LE(after.nodes, kMaxNodes);
      limits.features.aspiration = false;
      tt.clear();
      ASSERT_NE(after.nodes, search(*pos, limits, tt).nodes);
      fens.push_back(c.fen);
    }
    expect_legal_at_every_node_limit(features, fens);
  }
}

TEST(SearchLegal, StopSetBeforeTheCall) {
  Position pos = Position::startpos();
  const std::atomic<bool> stop = true;
  SearchLimits limits;
  limits.depth = 3;  // bounds the test if the flag is ignored
  limits.stop = &stop;
  TranspositionTable tt(1);
  const SearchResult result = search(pos, limits, tt);
  EXPECT_TRUE(is_legal(pos, result.best_move));
  EXPECT_EQ(result.depth, 0);
}

// The search stays on this thread because a secondary thread may have too small a stack.
TEST(SearchLegal, StopSetByAnotherThread) {
  constexpr std::uint64_t kBackstop = 100'000'000;
  Position pos = Position::startpos();
  const chess::Board before = pos.raw();
  std::atomic<bool> stop = false;
  SearchLimits limits = node_limit(kBackstop);
  limits.stop = &stop;
  // The delay only makes it likely that the search is running. The test holds without it.
  std::thread stopper([&stop] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    stop = true;
  });
  TranspositionTable tt(1);
  const SearchResult result = search(pos, limits, tt);
  stopper.join();
  EXPECT_TRUE(is_legal(pos, result.best_move));
  EXPECT_LT(result.nodes, kBackstop);
  EXPECT_TRUE(pos.raw().fullyEquals(before));
}

// One table for all games, so that it is full of other positions.
TEST(SearchLegal, RandomGames) {
  TranspositionTable tt(1);
  testing::for_each_random_game(4, [&tt](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [&tt](Position& p) {
      MoveList moves;
      p.legal_moves(moves);
      for (const SearchFeatures features :
           {SearchFeatures{.pvs = false, .null_move = false, .lmr = false, .aspiration = false},
            SearchFeatures{.pvs = true, .null_move = false, .lmr = false, .aspiration = false},
            SearchFeatures{.pvs = true, .null_move = true, .lmr = false, .aspiration = false},
            SearchFeatures{.pvs = true, .null_move = true, .lmr = true, .aspiration = false},
            SearchFeatures{.pvs = true, .null_move = true, .lmr = true, .aspiration = true}}) {
        SCOPED_TRACE(features.aspiration  ? "everything on"
                     : features.lmr       ? "PVS, null move and LMR"
                     : features.null_move ? "PVS and null move"
                     : features.pvs       ? "PVS"
                                          : "no features");
        const SearchResult result = search(p, node_limit(200, features), tt);
        if (moves.empty()) {
          EXPECT_EQ(result.best_move, Move(Move::NO_MOVE)) << p.fen();
        } else {
          EXPECT_TRUE(is_legal(p, result.best_move)) << p.fen();
        }
      }
    });
  });
}

// The search is asked for a move, so it must give one even where the game could be claimed drawn.
TEST(SearchLegal, DrawnRoots) {
  struct Case {
    const char* why;
    const char* fen;
    std::vector<const char*> history;
  };
  const std::vector<Case> cases = {
      {"clock at 100", "4k3/8/8/8/8/8/8/K2R4 w - - 100 90", {}},
      {"clock at 150", "4k3/8/8/8/8/8/8/K2R4 w - - 150 90", {}},
      {"third occurrence",
       "4k3/8/8/8/8/8/8/K2R4 w - - 0 1",
       {"d1d2", "e8e7", "d2d1", "e7e8", "d1d2", "e8e7", "d2d1", "e7e8"}},
      {"insufficient material", "4k3/8/8/8/8/8/8/4KN2 w - - 0 1", {}},
  };
  TranspositionTable tt(1);
  for (const Case& c : cases) {
    SCOPED_TRACE(c.why);
    auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    for (const char* text : c.history) {
      const auto move = pos->parse_uci(text);
      ASSERT_TRUE(move.has_value()) << text;
      pos->make(*move);
    }
    for (const SearchFeatures features :
         {SearchFeatures{.pvs = false, .null_move = false, .lmr = false, .aspiration = false},
          SearchFeatures{.pvs = true, .null_move = false, .lmr = false, .aspiration = false},
          SearchFeatures{.pvs = true, .null_move = true, .lmr = false, .aspiration = false}}) {
      SCOPED_TRACE(features.null_move ? "PVS and null move" : features.pvs ? "PVS" : "no features");
      SearchLimits limits;
      limits.depth = 3;
      limits.features = features;
      const SearchResult result = search(*pos, limits, tt);
      EXPECT_TRUE(is_legal(*pos, result.best_move));
      EXPECT_EQ(result.depth, 3);
    }
  }
}

}  // namespace
}  // namespace engine
