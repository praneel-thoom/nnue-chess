// The colour flip helper used by the symmetry tests (INV-S5).
#include "support/colour_flip.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>

#include "board/position.hpp"
#include "support/random_games.hpp"

namespace engine {
namespace {

using testing::flip_fen;

TEST(ColourFlip, Literals) {
  EXPECT_EQ(flip_fen("4k3/8/8/4p3/8/8/8/4K3 b - - 0 1"), "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
  EXPECT_EQ(flip_fen("r3k2r/8/8/3pP3/8/8/8/R3K2R w Kq d6 0 2"),
            "r3k2r/8/8/8/3Pp3/8/8/R3K2R b Qk d3 0 2");
}

TEST(ColourFlip, StartPosition) {
  EXPECT_EQ(flip_fen(Position::startpos().fen()),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
}

// Flipping twice gives the FEN back, and the flipped FEN is a valid position whose own FEN is the
// flipped text (no normalisation, for example of the en passant square, changes it).
TEST(ColourFlip, IsAnInvolutionAlongRandomGames) {
  int positions = 0;
  testing::for_each_random_game(4, [&](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [&](Position& p) {
      const std::string fen = p.fen();
      const std::string flipped = flip_fen(fen);
      EXPECT_EQ(flip_fen(flipped), fen);
      const std::optional<Position> other = Position::from_fen(flipped);
      ASSERT_TRUE(other.has_value()) << flipped;
      EXPECT_EQ(other->fen(), flipped);
      ++positions;
    });
  });
  EXPECT_GT(positions, 1000);
}

}  // namespace
}  // namespace engine
