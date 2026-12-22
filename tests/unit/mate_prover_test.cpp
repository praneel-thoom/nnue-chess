// The mate prover on positions whose values were worked out by hand.
#include "support/mate_prover.hpp"

#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "board/position.hpp"

namespace engine {
namespace {

using testing::MateProver;

Position parse(const char* fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.value_or(Position::startpos());
}

// Rooks on a2 and b1 against the king on h8. Ra7 or Rb7 takes the seventh rank, the king has only
// Kg8 left, and the other rook mates on the eighth. Taking the g-file instead fails: the king on e1
// blocks Rb1-g1, and after Ra2-g2 Kh7 it blocks Rb1-h1 too. No move mates at once.
TEST(MateProver, MateInTwo) {
  Position pos = parse("7k/8/8/8/8/8/R7/1R2K3 w - - 0 1");
  MateProver prover;
  EXPECT_FALSE(prover.mates_within(pos, 1));
  EXPECT_TRUE(prover.mates_within(pos, 2));
  EXPECT_EQ(prover.mate_distance(pos, 4), 2);
  EXPECT_EQ(prover.key_moves(pos, 2), (std::vector<std::string>{"a2a7", "b1b7"}));
  EXPECT_EQ(pos.fen(), "7k/8/8/8/8/8/R7/1R2K3 w - - 0 1");
}

// The same with colours exchanged; the king on e8 blocks the rooks in the same way.
TEST(MateProver, MateInTwoForBlack) {
  Position pos = parse("1r2k3/r7/8/8/8/8/8/7K b - - 0 1");
  MateProver prover;
  EXPECT_FALSE(prover.mates_within(pos, 1));
  EXPECT_TRUE(prover.mates_within(pos, 2));
  EXPECT_EQ(prover.key_moves(pos, 2), (std::vector<std::string>{"a7a2", "b8b2"}));
}

// From SearchExact.Mates: after Ra7 and Rb1 Black has only Kg8, and Rb8 mates.
TEST(MateProver, MatedInOne) {
  Position pos = parse("7k/R7/8/8/8/8/8/1R2K3 b - - 0 1");
  MateProver prover;
  EXPECT_FALSE(prover.mated_within(pos, 0));
  EXPECT_TRUE(prover.mated_within(pos, 1));
  EXPECT_EQ(prover.mated_distance(pos, 3), 1);
  EXPECT_EQ(prover.longest_defences(pos, 1), (std::vector<std::string>{"h8g8"}));
}

TEST(MateProver, Checkmate) {
  Position pos = parse("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
  MateProver prover;
  EXPECT_TRUE(prover.mated_within(pos, 0));
  EXPECT_EQ(prover.mated_distance(pos, 2), 0);
}

// Stalemate is not mate: Black has no move and is not in check.
TEST(MateProver, StalemateIsNoMate) {
  Position pos = parse("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
  MateProver prover;
  for (int n = 0; n <= 3; ++n) EXPECT_FALSE(prover.mated_within(pos, n)) << n;
  for (int n = 1; n <= 3; ++n) EXPECT_FALSE(prover.mates_within(pos, n)) << n;
}

// Qf7 would stalemate: g8 and g7 are covered by the queen, g7 and h7 by the king. Every other
// move to the eighth rank, Qg7 and Qh7 (both guarded by the king) mate at once.
TEST(MateProver, StalematingMoveIsNotAKeyMove) {
  Position pos = parse("7k/4Q3/6K1/8/8/8/8/8 w - - 0 1");
  MateProver prover;
  EXPECT_EQ(prover.key_moves(pos, 1),
            (std::vector<std::string>{"e7d8", "e7e8", "e7f8", "e7g7", "e7h7"}));
}

TEST(MateProver, BackRankMateInOne) {
  Position pos = parse("6k1/5ppp/8/8/8/8/8/K3R3 w - - 0 1");
  MateProver prover;
  EXPECT_EQ(prover.mate_distance(pos, 3), 1);
  EXPECT_EQ(prover.key_moves(pos, 1), (std::vector<std::string>{"e1e8"}));
}

TEST(MateProver, RequiresClockZero) {
  Position pos = parse("6k1/5ppp/8/8/8/8/8/K3R3 w - - 3 10");
  MateProver prover;
  EXPECT_THROW(prover.mates_within(pos, 1), std::invalid_argument);
}

}  // namespace
}  // namespace engine
