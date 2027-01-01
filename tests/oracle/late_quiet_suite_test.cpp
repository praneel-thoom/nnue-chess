// Late quiet move suite oracle (docs/decisions.md D-043, D-045). Protected.
//
// Late move reductions search a quiet move less deeply when it comes late in the move order. They
// are most likely to be wrong where the attacker has many moves and the one that wins is quiet.
// Every case is such a mate in three: after a longest defence the attacker has at least 20 moves,
// and each move that still mates in time is quiet and gives no check. The defender has a piece and
// is never in zugzwang, and null move pruning alone delays none of these mates. A delay therefore
// needs the reductions, but its size can come from both features together: the run with the
// reductions alone is printed beside the pinned one, to tell the two apart.
//
// The positions were found by a random search filtered by the exhaustive prover in
// tests/support/mate_prover.hpp, which shares no code with the search. They were fixed before late
// move reductions existed, so they were not chosen by what the reductions do to them.
//
// Suite/*: without late move reductions, the exact mate and the key move at depth 5, with null move
// pruning off and on, and with aspiration windows alone. With the reductions, the extra depth that
// the case pins, and a second pin with aspiration windows on as well. A pinned kNotFound is a known
// limit of the engine, not a goal.
// Proof/* (local label mate_proof): the prover recomputes every property named above.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/move_order.hpp"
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
constexpr int kMinAttackerMoves = 20;

struct LateQuietCase {
  const char* name;
  const char* fen;
  const char* key;      // the only move that mates in three
  const char* defence;  // a longest defence, after which the winning moves are all quiet
  std::vector<const char*> second;  // those moves, sorted
  testing::ExtraDepths extra;       // with null move pruning and LMR on, pinned exactly
  testing::ExtraDepths extra_all;   // with aspiration windows on as well, pinned exactly
};

const std::vector<LateQuietCase>& cases() {
  static const std::vector<LateQuietCase> kCases = {
      {"queen_rooks_knight",
       "5Q2/2p5/N7/2p1p2P/P1bP2R1/3k4/5p2/1R2K3 w - - 0 1",
       "f8f2",
       "c4e6",
       {"b1c1"},
       {1, 1, 1, 1},
       {1, 1, 1, 1}},
      {"queen_rook_knight",
       "5N2/5b2/7p/1Q3p1p/2p5/5PKr/2P1R3/6k1 w - - 0 1",
       "g3h3",
       "g1f1",
       {"e2g2", "e2h2"},
       {1, 4, 2, 4},
       {3, 4, 3, 4}},
      {"three_rooks_bishop",
       "n7/5R2/R1b1PR2/2pP2Kb/4P3/3p3k/7B/8 w - - 0 1",
       "f6f2",
       "a8b6",
       {"h2b8", "h2c7", "h2d6", "h2e5", "h2f4"},
       {2, 2, 2, 2},
       // Known limit with aspiration windows: by material with the table off, a mate in four is
       // found at depth 7 and ends the search (the stop rule of D-015), so the mate in three is
       // not found at any depth limit. The move that failed high goes first in the last search of
       // that depth, so the key move is tested against an ordinary score, where a null move
       // cutoff rejects it, and not against a mate score, where none is tried (D-045).
       //
       // By the HCE, with and without a table, a mate in four ends the search as well. There the
       // key move is the best one for a while, but with an ordinary score: the quiet second moves
       // that mate are reduced, and a null move cutoff rejects them. With a table the key move is
       // tested once more, against the mate in four, but the ordinary scores stored before answer
       // (D-048). Expectations like the others, not skips.
       {testing::kNotFound, 4, testing::kNotFound, testing::kNotFound}},
  };
  return kCases;
}

std::string case_name(const ::testing::TestParamInfo<LateQuietCase>& param_info) {
  return param_info.param.name;
}

Position parse(const std::string& fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.value_or(Position::startpos());
}

class Suite : public ::testing::TestWithParam<LateQuietCase> {};

TEST_P(Suite, FoundWithoutReductions) {
  const LateQuietCase& c = GetParam();
  Position pos = parse(c.fen);
  for (const SearchFeatures features :
       {SearchFeatures{.pvs = true, .null_move = false, .lmr = false, .aspiration = false},
        SearchFeatures{.pvs = true, .null_move = true, .lmr = false, .aspiration = false},
        SearchFeatures{.pvs = false, .null_move = false, .lmr = false, .aspiration = true},
        SearchFeatures{.pvs = true, .null_move = false, .lmr = false, .aspiration = true}}) {
    SCOPED_TRACE(features.pvs ? "PVS on" : "PVS off");
    SCOPED_TRACE(features.null_move ? "null move on" : "null move off");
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

TEST_P(Suite, ExtraDepthWithReductions) {
  const LateQuietCase& c = GetParam();
  Position pos = parse(c.fen);
  constexpr SearchFeatures kBoth = {
      .pvs = true, .null_move = true, .lmr = true, .aspiration = false};
  constexpr SearchFeatures kLmrAlone = {
      .pvs = true, .null_move = false, .lmr = true, .aspiration = false};
  const std::string name = c.name;
  EXPECT_EQ(testing::extra_depths(name + " both", pos, kDepth, kScore, kBoth), c.extra);
  testing::extra_depths(name + " lmr_alone", pos, kDepth, kScore, kLmrAlone);
}

TEST_P(Suite, ExtraDepthWithEverythingOn) {
  const LateQuietCase& c = GetParam();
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

bool has_piece(const Position& pos, Color side) {
  return pos.raw().hasNonPawnMaterial(side);
}

class Proof : public ::testing::TestWithParam<LateQuietCase> {};

TEST_P(Proof, TheSecondMoveIsQuietAndTheDefenderIsNotInZugzwang) {
  const LateQuietCase& c = GetParam();
  testing::MateProver prover;
  Position pos = parse(c.fen);
  EXPECT_EQ(prover.mate_distance(pos, kMovesToMate), kMovesToMate);
  EXPECT_EQ(prover.key_moves(pos, kMovesToMate), std::vector<std::string>{c.key});

  const std::optional<Move> key = pos.parse_uci(c.key);
  ASSERT_TRUE(key.has_value());
  pos.make(*key);
  const Color defender = pos.side_to_move();
  // In check a pass would not be possible, and "not in zugzwang" would mean nothing.
  ASSERT_FALSE(pos.in_check());
  EXPECT_TRUE(has_piece(pos, defender));
  Position passes = reset(pos, true);
  EXPECT_TRUE(prover.mates_within(passes, kMovesToMate - 1));

  Position defends = reset(pos, false);
  const std::vector<std::string> longest = prover.longest_defences(defends, kMovesToMate - 1);
  EXPECT_NE(std::find(longest.begin(), longest.end(), c.defence), longest.end());
  const std::optional<Move> defence = pos.parse_uci(c.defence);
  ASSERT_TRUE(defence.has_value());
  pos.make(*defence);
  EXPECT_TRUE(has_piece(pos, defender));
  MoveList moves;
  pos.legal_moves(moves);
  EXPECT_GE(moves.size(), kMinAttackerMoves);

  Position attacks = reset(pos, false);
  EXPECT_EQ(prover.mate_distance(attacks, kMovesToMate - 1), kMovesToMate - 1);
  EXPECT_EQ(prover.key_moves(attacks, kMovesToMate - 1),
            std::vector<std::string>(c.second.begin(), c.second.end()));
  for (const char* text : c.second) {
    SCOPED_TRACE(text);
    const std::optional<Move> move = attacks.parse_uci(text);
    ASSERT_TRUE(move.has_value());
    EXPECT_TRUE(is_quiet(attacks, *move));
    attacks.make(*move);
    ASSERT_FALSE(attacks.in_check());
    Position passes_again = reset(attacks, true);
    EXPECT_TRUE(prover.mates_within(passes_again, 1));
    attacks.unmake();
  }
}

INSTANTIATE_TEST_SUITE_P(Proof, Proof, ::testing::ValuesIn(cases()), case_name);

}  // namespace
}  // namespace engine
