// Self-play smoke check: the HCE against material only, from fixed openings with both colours
// (docs/decisions.md D-019). It guards against gross errors, such as a sign or orientation error
// that makes the HCE play worse than material. It is not a strength measurement: the games are
// deterministic and come from hand-picked openings, so no Elo or confidence interval follows from
// them. The M2 gate is the SPRT.
//
// Label `selfplay`, not run in CI. Standard output is deterministic, so two runs, or a clang and a
// GCC build, can be compared with diff. Elapsed time goes to standard error.
#include <gtest/gtest.h>

#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "support/selfplay.hpp"

namespace engine::testing {
namespace {

// Fixed before the first run and not changed after seeing a result.
constexpr MatchSettings kMatch{
    5000,  // nodes per move
    200,   // plies after the opening before the material rule decides
    300,   // material margin at the cap
    16,    // MiB per engine, new for each game
};
// 36 of 64 points, in half points. Equivalent to wins minus losses of at least 8.
constexpr int kPassHalfPoints = 72;

void play_match(std::size_t games_to_play, bool assert_criterion) {
  const auto start = std::chrono::steady_clock::now();
  const std::vector<ScheduledGame> games = schedule();
  ASSERT_LE(games_to_play, games.size());
  std::printf("settings: %zu openings, %zu games, %" PRIu64
              " nodes per move, cap %d plies after the opening, material margin %d, %zu MiB "
              "tables\n",
              kOpenings.size(), games_to_play, kMatch.nodes_per_move, kMatch.cap_plies,
              kMatch.material_margin, kMatch.table_mebibytes);
  std::printf("pass: HCE at least %d.%d points of %zu\n", kPassHalfPoints / 2,
              5 * (kPassHalfPoints % 2), games.size());

  int wins = 0;
  int draws = 0;
  int losses = 0;
  int half_points = 0;
  std::map<std::string, int> reasons;
  std::vector<int> pair_half_points(kOpenings.size(), 0);
  for (std::size_t g = 0; g < games_to_play; ++g) {
    const ScheduledGame& scheduled = games[g];
    const bool hce_white = scheduled.hce_color == Color::WHITE;
    const GameRecord game =
        play_game(kOpenings[scheduled.opening], hce_white ? Evaluator::kHce : Evaluator::kMaterial,
                  hce_white ? Evaluator::kMaterial : Evaluator::kHce, kMatch);
    ASSERT_TRUE(game.valid) << "game " << g + 1;
    const int points = hce_half_points(game.result.outcome, scheduled.hce_color);
    half_points += points;
    pair_half_points[scheduled.opening] += points;
    wins += points == 2 ? 1 : 0;
    draws += points == 1 ? 1 : 0;
    losses += points == 0 ? 1 : 0;
    ++reasons[to_string(game.result.reason)];
    std::printf("game %2zu opening %2zu hce %s result %-7s reason %-21s plies %3d hash %016" PRIx64
                " fen %s\n",
                g + 1, scheduled.opening + 1, hce_white ? "white" : "black",
                to_string(game.result.outcome), to_string(game.result.reason), game.plies,
                fnv1a(game.moves), game.final_fen.c_str());
    std::fflush(stdout);
  }

  std::printf("HCE: W %d D %d L %d, score %d.%d of %zu\n", wins, draws, losses, half_points / 2,
              5 * (half_points % 2), games_to_play);
  for (const auto& [reason, count] : reasons) std::printf("reason %s: %d\n", reason.c_str(), count);
  std::map<int, int> pair_counts;
  for (std::size_t i = 0; i < games_to_play / 2; ++i) ++pair_counts[pair_half_points[i]];
  for (auto it = pair_counts.rbegin(); it != pair_counts.rend(); ++it) {
    const int hce = it->first;
    const int other = 4 - hce;
    std::printf("pairs %d.%d-%d.%d: %d\n", hce / 2, 5 * (hce % 2), other / 2, 5 * (other % 2),
                it->second);
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::fprintf(stderr, "elapsed: %.1f s\n", seconds);

  if (!assert_criterion) {
    std::printf("SLICE: %zu games, no criterion\n", games_to_play);
    return;
  }
  const bool pass = half_points >= kPassHalfPoints;
  std::printf("%s: HCE score %d.%d, criterion at least %d.%d of %zu (W - L = %d, at least 8)\n",
              pass ? "PASS" : "FAIL", half_points / 2, 5 * (half_points % 2), kPassHalfPoints / 2,
              5 * (kPassHalfPoints % 2), games.size(), wins - losses);
  EXPECT_GE(half_points, kPassHalfPoints);
}

TEST(SelfPlayMatch, HceBeatsMaterial) {
  play_match(schedule().size(), true);
}

// For the runtime estimate before the first full run only. Not run by ctest.
TEST(SelfPlayMatch, DISABLED_FirstFourGames) {
  play_match(4, false);
}

}  // namespace
}  // namespace engine::testing
