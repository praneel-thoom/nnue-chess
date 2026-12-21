// Material values, and symmetry between the colours (prepares INV-S5).
#include "eval/material.hpp"

#include <gtest/gtest.h>

#include "board/position.hpp"

namespace engine {
namespace {

int evaluate(const char* fen) {
  const auto pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? evaluate_material(*pos) : -99999;
}

TEST(Material, StartposIsBalanced) {
  EXPECT_EQ(evaluate_material(Position::startpos()), 0);
}

TEST(Material, OneOfEachPiece) {
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"), 100);
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/1N2K3 w - - 0 1"), 320);
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1"), 330);
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"), 500);
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"), 900);
}

TEST(Material, IsSeenFromTheSideToMove) {
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/R3K3 b - - 0 1"), -500);
  EXPECT_EQ(evaluate("r3k3/8/8/8/8/8/8/4K3 b - - 0 1"), 500);
  EXPECT_EQ(evaluate("r3k3/8/8/8/8/8/8/4K3 w - - 0 1"), -500);
  // Two pieces of a kind count twice: 2 * 500 + 100 - 900.
  EXPECT_EQ(evaluate("3qk3/8/8/8/8/8/P7/R3K2R w - - 0 1"), 200);
}

// The flipped position has the ranks mirrored and all colours exchanged, the side to move
// included. The pairs are written by hand.
TEST(Material, SameScoreForTheFlippedPosition) {
  struct Pair {
    const char* fen;
    const char* flipped;
    int score;
  };
  constexpr Pair kPairs[] = {
      {"4k3/8/8/8/8/8/PP6/1N2K3 w - - 0 1", "1n2k3/pp6/8/8/8/8/8/4K3 b - - 0 1", 520},
      {"r3k3/1p6/8/8/8/8/8/2B1K3 w - - 0 1", "2b1k3/8/8/8/8/8/1P6/R3K3 b - - 0 1", -270},
      {"3qk3/8/8/8/8/8/P7/R3K3 b - - 0 1", "r3k3/p7/8/8/8/8/8/3QK3 w - - 0 1", 300},
      {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "8/4p1p1/8/1r3P1K/kp5R/3P4/2P5/8 b - - 0 1", 0},
  };
  for (const Pair& pair : kPairs) {
    SCOPED_TRACE(pair.fen);
    EXPECT_EQ(evaluate(pair.fen), pair.score);
    EXPECT_EQ(evaluate(pair.flipped), pair.score);
  }
}

}  // namespace
}  // namespace engine
