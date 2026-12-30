// Zugzwang suite oracle (docs/decisions.md D-041, D-043, D-045). Protected.
//
// Null move pruning assumes that some move is at least as good as passing. In zugzwang that is
// false. Every case is a mate in three whose key move is quiet and leaves the defender in zugzwang:
// every move allows the mate in time, a pass would not. The defender's node is then three or more
// plies deep, so that null move pruning can act there.
//
// The positions were found by a random search over small sets of pieces, filtered by the exhaustive
// prover in tests/support/mate_prover.hpp, which shares no code with the search. Proof/* (local
// label mate_proof) reruns it on every case.
//
// Suite/*: without null move pruning, the exact mate and the key move at depth 5, with aspiration
// windows off and on. With null move pruning, the extra depth that the case pins: 0 if the defender
// has only pawns, where it is switched off; the measured number if the defender has a piece, where
// it is unsound. A second pin holds the same with late move reductions on as well, and a third with
// aspiration windows on too. A pinned kNotFound is a known limit of the engine, not a goal.
#include <gtest/gtest.h>

#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/score.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "support/extra_depth.hpp"
#include "support/mate_prover.hpp"

namespace engine {
namespace {

constexpr int kMovesToMate = 3;
constexpr int kDepth = 2 * kMovesToMate - 1;
constexpr int kScore = kMate - kDepth;

struct ZugzwangCase {
  const char* name;
  const char* fen;
  const char* key;  // the only move that mates in three
  bool defender_has_piece;
  testing::ExtraDepths extra;      // with null move pruning on, pinned exactly
  testing::ExtraDepths extra_lmr;  // with late move reductions on as well, pinned exactly
  testing::ExtraDepths extra_all;  // with aspiration windows on too, pinned exactly
};

const std::vector<ZugzwangCase>& cases() {
  static const std::vector<ZugzwangCase> kCases = {
      {"pawns_queen",
       "8/1pK2Q2/8/k7/8/8/8/8 w - - 0 1",
       "f7b3",
       false,
       {0, 0, 0, 0},
       {0, 0, 0, 0},
       {0, 0, 0, 0}},
      {"pawns_rook",
       "8/8/8/8/1R3p2/8/7k/4K3 w - - 0 1",
       "e1f2",
       false,
       {0, 0, 0, 0},
       {0, 0, 0, 0},
       {0, 0, 0, 0}},
      {"pawns_blocked",
       "6k1/8/R3K3/5p2/5P2/8/8/8 w - - 0 1",
       "e6f6",
       false,
       {0, 0, 0, 0},
       {1, 1, 1, 1},
       {1, 1, 1, 1}},
      {"bishop_queen_knight",
       "k7/2b2Q2/N7/2K5/8/8/8/8 w - - 0 1",
       "c5c6",
       true,
       {2, 2, 2, 2},
       {2, 2, 2, 2},
       {2, 2, 2, 2}},
      {"bishop_rook",
       "8/8/2R5/8/8/4K2b/8/7k w - - 0 1",
       "e3f2",
       true,
       {3, 3, 3, 3},
       {4, 4, 4, 3},
       {4, 4, 4, 3}},
      {"knight_queen",
       "8/8/8/8/1K3n2/8/4Q3/1k6 w - - 0 1",
       "e2d2",
       true,
       {4, 4, 4, 4},
       // Known limit with reductions: by the HCE with the table off, not found within 4 plies.
       {4, 4, testing::kNotFound, 4},
       {4, 4, testing::kNotFound, 4}},
      // Known limit: with null move pruning on, no configuration finds this mate within 4 extra
      // plies. An expectation like the others, not a skip: finding it fails the test too.
      {"knight_rook_knight",
       "8/5R2/8/k7/2K5/8/n1N5/8 w - - 0 1",
       "f7f6",
       true,
       {testing::kNotFound, testing::kNotFound, testing::kNotFound, testing::kNotFound},
       {testing::kNotFound, testing::kNotFound, testing::kNotFound, testing::kNotFound},
       {testing::kNotFound, testing::kNotFound, testing::kNotFound, testing::kNotFound}},
  };
  return kCases;
}

std::string case_name(const ::testing::TestParamInfo<ZugzwangCase>& param_info) {
  return param_info.param.name;
}

Position parse(const std::string& fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.value_or(Position::startpos());
}

class Suite : public ::testing::TestWithParam<ZugzwangCase> {};

TEST_P(Suite, FoundWithoutNullMove) {
  const ZugzwangCase& c = GetParam();
  Position pos = parse(c.fen);
  for (const SearchFeatures features :
       {SearchFeatures{.pvs = false, .null_move = false, .lmr = false, .aspiration = false},
        SearchFeatures{.pvs = true, .null_move = false, .lmr = false, .aspiration = false},
        SearchFeatures{.pvs = false, .null_move = false, .lmr = false, .aspiration = true},
        SearchFeatures{.pvs = true, .null_move = false, .lmr = false, .aspiration = true}}) {
    SCOPED_TRACE(features.pvs ? "PVS on" : "PVS off");
    SCOPED_TRACE(features.aspiration ? "aspiration on" : "aspiration off");
    for (const Evaluator evaluator : {Evaluator::kMaterial, Evaluator::kHce}) {
      SCOPED_TRACE(evaluator == Evaluator::kHce ? "HCE" : "material");
      for (const std::size_t size : {std::size_t{0}, std::size_t{16}}) {
        SCOPED_TRACE(size == 0 ? "table off" : "new table");
        SearchLimits limits;
        limits.depth = kDepth;
        limits.evaluator = evaluator;
        limits.features = features;
        TranspositionTable tt(size);
        const SearchResult r = search(pos, limits, tt);
        EXPECT_EQ(r.score, kScore);
        EXPECT_EQ(Position::to_uci(r.best_move), c.key);
      }
    }
  }
}

TEST_P(Suite, ExtraDepthWithNullMove) {
  const ZugzwangCase& c = GetParam();
  Position pos = parse(c.fen);
  constexpr SearchFeatures kOn = {
      .pvs = true, .null_move = true, .lmr = false, .aspiration = false};
  EXPECT_EQ(testing::extra_depths(c.name, pos, kDepth, kScore, kOn), c.extra);
}

// The delay can come from either feature or from both together. The run with late move reductions
// alone is printed only, to tell which; the engine does not play in that configuration.
TEST_P(Suite, ExtraDepthWithNullMoveAndLmr) {
  const ZugzwangCase& c = GetParam();
  Position pos = parse(c.fen);
  constexpr SearchFeatures kBoth = {
      .pvs = true, .null_move = true, .lmr = true, .aspiration = false};
  constexpr SearchFeatures kLmrAlone = {
      .pvs = true, .null_move = false, .lmr = true, .aspiration = false};
  const std::string name = c.name;
  EXPECT_EQ(testing::extra_depths(name + " both", pos, kDepth, kScore, kBoth), c.extra_lmr);
  testing::extra_depths(name + " lmr_alone", pos, kDepth, kScore, kLmrAlone);
}

TEST_P(Suite, ExtraDepthWithEverythingOn) {
  const ZugzwangCase& c = GetParam();
  Position pos = parse(c.fen);
  constexpr SearchFeatures kAll = {.pvs = true, .null_move = true, .lmr = true, .aspiration = true};
  EXPECT_EQ(testing::extra_depths(c.name, pos, kDepth, kScore, kAll), c.extra_all);
}

INSTANTIATE_TEST_SUITE_P(Suite, Suite, ::testing::ValuesIn(cases()), case_name);

// The position with the clock at 0, as the prover needs it, and the other side to move if `pass`.
Position reset(const Position& pos, bool pass) {
  std::istringstream in(pos.fen());
  std::string board, side, castling;
  in >> board >> side >> castling;
  if (pass) side = side == "w" ? "b" : "w";
  return parse(board + " " + side + " " + castling + " - 0 1");
}

class Proof : public ::testing::TestWithParam<ZugzwangCase> {};

TEST_P(Proof, TheKeyMoveLeavesTheDefenderInZugzwang) {
  const ZugzwangCase& c = GetParam();
  testing::MateProver prover;
  Position pos = parse(c.fen);
  EXPECT_EQ(prover.mate_distance(pos, kMovesToMate), kMovesToMate);
  EXPECT_EQ(prover.key_moves(pos, kMovesToMate), std::vector<std::string>{c.key});

  const std::optional<Move> key = pos.parse_uci(c.key);
  ASSERT_TRUE(key.has_value());
  EXPECT_EQ(pos.move_facts(*key).captured, Piece(Piece::NONE));
  pos.make(*key);
  EXPECT_FALSE(pos.in_check());
  EXPECT_EQ(pos.raw().hasNonPawnMaterial(pos.side_to_move()), c.defender_has_piece);
  Position moves = reset(pos, false);
  EXPECT_TRUE(prover.mated_within(moves, kMovesToMate - 1));
  Position passes = reset(pos, true);
  EXPECT_FALSE(prover.mates_within(passes, kMovesToMate - 1));
}

INSTANTIATE_TEST_SUITE_P(Proof, Proof, ::testing::ValuesIn(cases()), case_name);

}  // namespace
}  // namespace engine
