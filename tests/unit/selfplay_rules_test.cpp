// Rules of the self-play harness in tests/support/selfplay.hpp: adjudication, schedule, openings,
// and one short real game. Expected results were worked out by hand from the positions.
#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <set>
#include <string>

#include "board/position.hpp"
#include "eval/material.hpp"
#include "support/selfplay.hpp"

namespace engine::testing {
namespace {

constexpr MatchSettings kRules{1000, 200, 300, 1};

Position parse(const char* fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? *pos : Position::startpos();
}

void expect_result(const std::optional<Adjudication>& result, Outcome outcome, Reason reason) {
  ASSERT_TRUE(result.has_value());
  EXPECT_STREQ(to_string(result->outcome), to_string(outcome));
  EXPECT_STREQ(to_string(result->reason), to_string(reason));
}

TEST(SelfPlayRules, Checkmate) {
  Position pos = Position::startpos();
  ASSERT_TRUE(apply_line(pos, "f2f3 e7e5 g2g4 d8h4"));
  expect_result(adjudicate(pos, 0, kRules), Outcome::kBlackWins, Reason::kCheckmate);
}

TEST(SelfPlayRules, Stalemate) {
  expect_result(adjudicate(parse("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 0, kRules), Outcome::kDraw,
                Reason::kStalemate);
}

// Ra8 mates on the hundredth ply: the mate counts, as in the search.
TEST(SelfPlayRules, MateGoesBeforeTheFiftyMoveRule) {
  expect_result(adjudicate(parse("R3k3/8/4K3/8/8/8/8/8 b - - 100 80"), 0, kRules),
                Outcome::kWhiteWins, Reason::kCheckmate);
}

TEST(SelfPlayRules, FiftyMoveRule) {
  expect_result(adjudicate(parse("4k3/8/8/8/8/8/8/R3K3 b - - 100 80"), 0, kRules), Outcome::kDraw,
                Reason::kFiftyMoves);
}

TEST(SelfPlayRules, Repetition) {
  // The knights go out and back twice: the start position occurs for the second time after four
  // plies and for the third time after eight.
  Position pos = Position::startpos();
  ASSERT_TRUE(apply_line(pos, "g1f3 g8f6 f3g1 f6g8"));
  EXPECT_FALSE(adjudicate(pos, 4, kRules).has_value());
  ASSERT_TRUE(apply_line(pos, "g1f3 g8f6 f3g1 f6g8"));
  expect_result(adjudicate(pos, 8, kRules), Outcome::kDraw, Reason::kRepetition);
}

TEST(SelfPlayRules, InsufficientMaterial) {
  expect_result(adjudicate(parse("8/8/4k3/8/8/4K3/8/8 w - - 0 1"), 0, kRules), Outcome::kDraw,
                Reason::kInsufficientMaterial);
}

// Material is read from White whoever is to move. A pawn is less than the margin of 300.
TEST(SelfPlayRules, MoveCap) {
  const int cap = kRules.cap_plies;
  expect_result(adjudicate(parse("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"), cap, kRules),
                Outcome::kWhiteWins, Reason::kCap);
  expect_result(adjudicate(parse("4k3/8/8/8/8/8/8/R3K3 b - - 0 1"), cap, kRules),
                Outcome::kWhiteWins, Reason::kCap);
  expect_result(adjudicate(parse("r3k3/8/8/8/8/8/8/4K3 w - - 0 1"), cap, kRules),
                Outcome::kBlackWins, Reason::kCap);
  expect_result(adjudicate(parse("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1"), cap, kRules), Outcome::kDraw,
                Reason::kCap);
  EXPECT_FALSE(adjudicate(parse("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"), cap - 1, kRules).has_value());
}

TEST(SelfPlayRules, Schedule) {
  const auto games = schedule();
  ASSERT_EQ(games.size(), 64U);
  ASSERT_EQ(kOpenings.size(), 32U);
  for (std::size_t i = 0; i < kOpenings.size(); ++i) {
    SCOPED_TRACE(kOpenings[i]);
    // Each pair is adjacent: the same opening, the HCE White in one game and Black in the other.
    EXPECT_EQ(games[2 * i].opening, i);
    EXPECT_EQ(games[2 * i + 1].opening, i);
    EXPECT_EQ(games[2 * i].hce_color, Color::WHITE);
    EXPECT_EQ(games[2 * i + 1].hce_color, Color::BLACK);
  }
}

TEST(SelfPlayRules, OpeningsAreLegalBalancedAndDistinct) {
  std::set<std::uint64_t> keys;
  for (const char* line : kOpenings) {
    SCOPED_TRACE(line);
    Position pos = Position::startpos();
    ASSERT_TRUE(apply_line(pos, line));
    EXPECT_EQ(pos.side_to_move(), Color::WHITE);
    EXPECT_EQ(evaluate_material(pos), 0);
    EXPECT_FALSE(adjudicate(pos, 0, kRules).has_value());
    keys.insert(pos.key());
  }
  EXPECT_EQ(keys.size(), kOpenings.size());
}

TEST(SelfPlayRules, HalfPoints) {
  EXPECT_EQ(hce_half_points(Outcome::kWhiteWins, Color::WHITE), 2);
  EXPECT_EQ(hce_half_points(Outcome::kWhiteWins, Color::BLACK), 0);
  EXPECT_EQ(hce_half_points(Outcome::kBlackWins, Color::BLACK), 2);
  EXPECT_EQ(hce_half_points(Outcome::kBlackWins, Color::WHITE), 0);
  EXPECT_EQ(hce_half_points(Outcome::kDraw, Color::WHITE), 1);
}

// One real game, short, so that the harness runs in CI and in the sanitizer build. Its nodes per
// second, on standard error, give a first estimate of the match time.
TEST(SelfPlayRules, AShortRealGameIsDeterministic) {
  constexpr MatchSettings kShort{1000, 20, 300, 1};
  const auto start = std::chrono::steady_clock::now();
  const GameRecord first = play_game(kOpenings[0], Evaluator::kHce, Evaluator::kMaterial, kShort);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  ASSERT_TRUE(first.valid);
  EXPECT_GT(first.plies, 0);
  EXPECT_LE(first.plies, kShort.cap_plies);
  EXPECT_EQ(first.moves.size(), static_cast<std::size_t>(first.plies));
  const GameRecord second = play_game(kOpenings[0], Evaluator::kHce, Evaluator::kMaterial, kShort);
  EXPECT_EQ(second.moves, first.moves);
  EXPECT_EQ(second.final_fen, first.final_fen);
  std::cerr << "short game: " << first.plies << " plies at " << kShort.nodes_per_move
            << " nodes per move in " << seconds << " s, at most "
            << static_cast<double>(first.plies) * static_cast<double>(kShort.nodes_per_move) /
                   seconds
            << " nodes per second\n";
}

}  // namespace
}  // namespace engine::testing
