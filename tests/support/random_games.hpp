// Seeded random games for property tests (INV-B2, INV-B3, and later INV-N1 and INV-N3).
#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "board/position.hpp"

namespace engine::testing {

// The start position, Kiwipete, and positions 3 to 5 of the Chess Programming Wiki perft page.
// Together they reach castling, en passant (legal and illegal) and promotions early.
inline constexpr std::array<const char*, 5> kStartFens = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
};

// Fixed by default so that CI is reproducible. Set NNUE_TEST_SEED to explore other games or to
// replay a failure.
inline std::uint64_t base_seed() {
  constexpr std::uint64_t kDefaultSeed = 20261220;
  const char* text = std::getenv("NNUE_TEST_SEED");
  return text == nullptr ? kDefaultSeed : std::strtoull(text, nullptr, 10);
}

// What a test actually exercised. Tests assert that every count is positive, so that a walk that
// never meets a special move cannot pass by accident.
struct MoveCounts {
  int captures = 0;
  int promotions = 0;
  int castling = 0;
  int en_passant = 0;
  int null_moves = 0;

  // `pos` is the position before the move.
  void add(const Position& pos, Move move) {
    const auto type = move.typeOf();
    if (type == Move::CASTLING) {
      ++castling;
    } else if (type == Move::ENPASSANT) {
      ++en_passant;
    } else if (pos.piece_at(move.to()) != Piece::NONE) {
      ++captures;
    }
    if (type == Move::PROMOTION) ++promotions;
  }

  void expect_all_positive() const {
    EXPECT_GT(captures, 0);
    EXPECT_GT(promotions, 0);
    EXPECT_GT(castling, 0);
    EXPECT_GT(en_passant, 0);
    EXPECT_GT(null_moves, 0);
  }
};

struct Step {
  Move move;
  bool is_null;
};

// Plays random moves on `pos` and returns them. `on_ply` runs on the first position and after
// every move, and may change the position as long as it restores it. The game ends when there is
// no legal move, at halfmove clock 100, after 200 plies, or as soon as a check has failed.
template <typename OnPly>
std::vector<Step> play_random_game(Position& pos, std::uint64_t seed, OnPly&& on_ply) {
  constexpr int kMaxPlies = 200;
  constexpr std::uint64_t kNullMoveInterval = 16;  // about one null move in 16 plies

  std::mt19937_64 rng(seed);
  std::vector<Step> steps;
  on_ply(pos);
  for (int ply = 0; ply < kMaxPlies; ++ply) {
    if (::testing::Test::HasFailure() || pos.raw().halfMoveClock() >= 100) break;
    MoveList moves;
    pos.legal_moves(moves);
    if (moves.empty()) break;

    // Modulo rather than std::uniform_int_distribution, whose output differs between standard
    // libraries. The slight bias does not matter here.
    if (!pos.in_check() && rng() % kNullMoveInterval == 0) {
      steps.push_back({Move(Move::NULL_MOVE), true});
      pos.make_null();
    } else {
      const auto index = rng() % static_cast<std::uint64_t>(moves.size());
      const Move move = moves[static_cast<int>(index)];
      steps.push_back({move, false});
      pos.make(move);
    }
    on_ply(pos);
  }
  return steps;
}

// Calls play(pos, seed) for `games` games from each start position. A failure prints the seed.
template <typename Play>
void for_each_random_game(int games, Play&& play) {
  const std::uint64_t base = base_seed();
  std::uint64_t index = 0;
  for (const char* fen : kStartFens) {
    for (int game = 0; game < games; ++game, ++index) {
      SCOPED_TRACE("NNUE_TEST_SEED=" + std::to_string(base) + " game " + std::to_string(index) +
                   " from " + fen);
      auto pos = Position::from_fen(fen);
      ASSERT_TRUE(pos.has_value());
      ASSERT_EQ(pos->fen(), fen);
      play(*pos, base + index);
      if (::testing::Test::HasFailure()) return;
    }
  }
}

}  // namespace engine::testing
