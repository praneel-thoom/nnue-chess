// Colour symmetry oracle (spec INV-S5; docs/decisions.md D-022). Protected.
//
// eval(pos) == eval(colour flip of pos), exactly, from the side to move, for every evaluator. The
// NNUE joins at M5. Equality only: literal scores are in hce_test.cpp and material_test.cpp.
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "support/colour_flip.hpp"
#include "support/random_games.hpp"

namespace engine {
namespace {

using testing::flip_fen;

// The untuned HCE is here while the option TunedHCE can select it (docs/decisions.md D-048).
constexpr Evaluator kEvaluators[] = {Evaluator::kMaterial, Evaluator::kHce, Evaluator::kUntunedHce};

std::string evaluator_name(Evaluator e) {
  if (e == Evaluator::kUntunedHce) return "untuned HCE";
  return e == Evaluator::kHce ? "HCE" : "material";
}

// Both FENs written by hand. Each FEN is in the form Position::fen() writes, so that an en passant
// square or castling right that the board wrapper would drop cannot make a pair pass by accident.
constexpr std::pair<const char*, const char*> kPairs[] = {
    // Black to move on the left.
    {"4k3/8/8/4p3/8/8/8/4K3 b - - 0 1", "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1"},
    // Castling rights on one wing for each side.
    {"r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1"},
    // A legal en passant capture.
    {"rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
     "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 3"},
    // Promotions pending for both sides.
    {"8/1P2k3/8/8/8/8/5p2/K7 w - - 0 1", "k7/5P2/8/8/8/8/1p2K3/8 b - - 0 1"},
    // A middlegame, castling rights for one side only.
    {"r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8",
     "r2qkb1r/pp3ppp/2n1pn2/2pp4/3P4/2N1PN2/PP2BPPP/R1BQ1RK1 b kq - 0 8"},
    // Bishops of both colours, kings in the centre.
    {"8/5k2/3b4/8/8/2B1K3/8/8 w - - 0 1", "8/8/2b1k3/8/8/3B4/5K2/8 b - - 0 1"},
    // Queens, rooks and a knight, clocks other than zero.
    {"6k1/1q3ppp/2r5/8/8/5N2/1Q3PPP/3R2K1 w - - 3 25",
     "3r2k1/1q3ppp/5n2/8/8/2R5/1Q3PPP/6K1 b - - 3 25"},
    // Position 3 of the perft page and its flip.
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "8/4p1p1/8/1r3P1K/kp5R/3P4/2P5/8 b - - 0 1"},
};

TEST(Symmetry, HandWrittenPairs) {
  for (const Evaluator e : kEvaluators) {
    SCOPED_TRACE(evaluator_name(e));
    for (const auto& [fen, flipped] : kPairs) {
      SCOPED_TRACE(fen);
      EXPECT_EQ(flip_fen(fen), flipped);
      const std::optional<Position> a = Position::from_fen(fen);
      const std::optional<Position> b = Position::from_fen(flipped);
      ASSERT_TRUE(a.has_value() && b.has_value());
      EXPECT_EQ(a->fen(), fen);
      EXPECT_EQ(b->fen(), flipped);
      EXPECT_EQ(evaluate(*a, e), evaluate(*b, e));
    }
  }
}

// Five start positions, eight seeded games each; every position and its flip.
TEST(Symmetry, AlongRandomGames) {
  for (const Evaluator e : kEvaluators) {
    SCOPED_TRACE(evaluator_name(e));
    int positions = 0;
    testing::for_each_random_game(8, [&](Position& pos, std::uint64_t seed) {
      testing::play_random_game(pos, seed, [&](Position& p) {
        const std::string flipped_fen = flip_fen(p.fen());
        const std::optional<Position> flipped = Position::from_fen(flipped_fen);
        ASSERT_TRUE(flipped.has_value()) << flipped_fen;
        EXPECT_EQ(evaluate(p, e), evaluate(*flipped, e)) << p.fen();
        ++positions;
      });
    });
    EXPECT_GE(positions, 1000);
  }
}

}  // namespace
}  // namespace engine
