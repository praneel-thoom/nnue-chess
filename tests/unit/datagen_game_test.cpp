// Selfplay games for training data (src/datagen/game.hpp, D-030): termination rules, ported from
// the smoke-check harness tests in selfplay_rules_test.cpp, win adjudication, settings, and real
// games: determinism, the labels against fresh searches, the move cap, and a golden hash that pins
// the games across the CI builds, as the bench signature pins the search.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "board/position.hpp"
#include "datagen/filter.hpp"
#include "datagen/format.hpp"
#include "datagen/game.hpp"
#include "datagen/rng.hpp"
#include "search/score.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace engine::datagen {
namespace {

constexpr int kNoCap = 254;

Position parse(std::string_view fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? *pos : Position::startpos();
}

bool play(Position& pos, std::string_view moves) {
  std::string text;
  for (const char c : std::string(moves) + " ") {
    if (c != ' ') {
      text += c;
      continue;
    }
    if (text.empty()) continue;
    const std::optional<Move> move = pos.parse_uci(text);
    if (!move.has_value()) {
      ADD_FAILURE() << "illegal move " << text;
      return false;
    }
    pos.make(*move);
    text.clear();
  }
  return true;
}

void expect_end(const std::optional<Ending>& end, Termination termination, Result result) {
  ASSERT_TRUE(end.has_value());
  EXPECT_STREQ(to_string(end->termination), to_string(termination));
  EXPECT_EQ(end->result, result);
}

// Termination, ported from SelfPlayRules in selfplay_rules_test.cpp.

TEST(DatagenTermination, Checkmate) {
  Position pos = Position::startpos();
  ASSERT_TRUE(play(pos, "f2f3 e7e5 g2g4 d8h4"));
  expect_end(game_end(pos, std::nullopt, kNoCap), Termination::kCheckmate, Result::kBlackWins);
}

TEST(DatagenTermination, Stalemate) {
  expect_end(game_end(parse("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), std::nullopt, kNoCap),
             Termination::kStalemate, Result::kDraw);
}

// Ra8 mates on the hundredth ply: the mate counts, as in the search (D-015).
TEST(DatagenTermination, MateGoesBeforeTheFiftyMoveRule) {
  expect_end(game_end(parse("R3k3/8/4K3/8/8/8/8/8 b - - 100 80"), std::nullopt, kNoCap),
             Termination::kCheckmate, Result::kWhiteWins);
}

TEST(DatagenTermination, FiftyMoveRule) {
  expect_end(game_end(parse("4k3/8/8/8/8/8/8/R3K3 b - - 100 80"), std::nullopt, kNoCap),
             Termination::kFiftyMoves, Result::kDraw);
  EXPECT_FALSE(game_end(parse("4k3/8/8/8/8/8/8/R3K3 b - - 99 80"), std::nullopt, kNoCap));
}

TEST(DatagenTermination, Repetition) {
  // The knights go out and back twice: the start position occurs for the second time after four
  // plies and for the third time after eight.
  Position pos = Position::startpos();
  ASSERT_TRUE(play(pos, "g1f3 g8f6 f3g1 f6g8"));
  EXPECT_FALSE(game_end(pos, std::nullopt, kNoCap).has_value());
  ASSERT_TRUE(play(pos, "g1f3 g8f6 f3g1 f6g8"));
  expect_end(game_end(pos, std::nullopt, kNoCap), Termination::kRepetition, Result::kDraw);
}

TEST(DatagenTermination, InsufficientMaterial) {
  expect_end(game_end(parse("8/8/4k3/8/8/4K3/8/8 w - - 0 1"), std::nullopt, kNoCap),
             Termination::kInsufficientMaterial, Result::kDraw);
}

// The draw rules in their order: stalemate, halfmove clock 100, threefold repetition, insufficient
// material (D-030). Each position below meets two of them, so a swap of the two changes the
// termination reported.
TEST(DatagenTermination, StalemateGoesBeforeTheFiftyMoveRule) {
  expect_end(game_end(parse("7k/5Q2/6K1/8/8/8/8/8 b - - 100 80"), std::nullopt, kNoCap),
             Termination::kStalemate, Result::kDraw);
}

TEST(DatagenTermination, FiftyMoveRuleGoesBeforeRepetition) {
  // Knight and king go out and back twice: the starting position occurs for the third time, on the
  // ply that brings the halfmove clock to 100.
  Position pos = parse("4k3/8/8/8/8/8/8/R3K1N1 w - - 92 60");
  ASSERT_TRUE(play(pos, "g1f3 e8d8 f3g1 d8e8 g1f3 e8d8 f3g1 d8e8"));
  ASSERT_EQ(pos.halfmove_clock(), 100);
  ASSERT_TRUE(pos.is_repetition(0));
  expect_end(game_end(pos, std::nullopt, kNoCap), Termination::kFiftyMoves, Result::kDraw);
}

TEST(DatagenTermination, FiftyMoveRuleGoesBeforeInsufficientMaterial) {
  expect_end(game_end(parse("8/8/4k3/8/8/4K3/8/8 w - - 100 80"), std::nullopt, kNoCap),
             Termination::kFiftyMoves, Result::kDraw);
}

TEST(DatagenTermination, RepetitionGoesBeforeInsufficientMaterial) {
  Position pos = parse("4k3/8/8/8/8/8/8/4K1N1 w - - 0 1");
  ASSERT_TRUE(pos.is_insufficient_material());
  ASSERT_TRUE(play(pos, "g1f3 e8d8 f3g1 d8e8 g1f3 e8d8 f3g1 d8e8"));
  ASSERT_TRUE(pos.is_repetition(0));
  expect_end(game_end(pos, std::nullopt, kNoCap), Termination::kRepetition, Result::kDraw);
}

// The cap reads the fullmove number of the position about to be searched.
TEST(DatagenTermination, MoveCap) {
  const Position pos = parse("4k3/8/8/8/8/8/8/R3K3 w - - 0 200");
  EXPECT_FALSE(game_end(pos, std::nullopt, 200).has_value());
  const std::optional<Ending> end = game_end(pos, std::nullopt, 199);
  ASSERT_TRUE(end.has_value());
  EXPECT_EQ(end->termination, Termination::kMoveCap);
  // The start position is never capped at the smallest cap.
  EXPECT_FALSE(game_end(Position::startpos(), std::nullopt, 1).has_value());
}

// Win adjudication comes after the natural ends and before the move cap.
TEST(DatagenTermination, WinAdjudicationOrder) {
  expect_end(game_end(parse("8/8/4k3/8/8/4K3/8/8 w - - 0 1"), Result::kWhiteWins, kNoCap),
             Termination::kInsufficientMaterial, Result::kDraw);
  expect_end(game_end(parse("4k3/8/8/8/8/8/8/R3K3 b - - 100 80"), Result::kBlackWins, kNoCap),
             Termination::kFiftyMoves, Result::kDraw);
  const Position late = parse("4k3/8/8/8/8/8/8/R3K3 w - - 0 200");
  expect_end(game_end(late, Result::kWhiteWins, 199), Termination::kWinAdjudication,
             Result::kWhiteWins);
  expect_end(game_end(late, Result::kBlackWins, 255), Termination::kWinAdjudication,
             Result::kBlackWins);
}

TEST(DatagenTermination, Names) {
  EXPECT_STREQ(to_string(Termination::kCheckmate), "checkmate");
  EXPECT_STREQ(to_string(Termination::kStalemate), "stalemate");
  EXPECT_STREQ(to_string(Termination::kFiftyMoves), "fifty-moves");
  EXPECT_STREQ(to_string(Termination::kRepetition), "repetition");
  EXPECT_STREQ(to_string(Termination::kInsufficientMaterial), "insufficient-material");
  EXPECT_STREQ(to_string(Termination::kWinAdjudication), "win-adjudication");
  EXPECT_STREQ(to_string(Termination::kMoveCap), "move-cap");
  EXPECT_STREQ(to_string(GameStatus::kFinished), "finished");
  EXPECT_STREQ(to_string(GameStatus::kMoveCap), "move-cap");
  EXPECT_STREQ(to_string(GameStatus::kOpeningRejected), "opening-rejected");
}

// Win adjudication on hand-made score sequences.

TEST(DatagenWinAdjudicator, NeedsTheGivenNumberOfScoresInOneDirection) {
  WinAdjudicator win({500, 3, true});
  win.add(600);
  win.add(500);
  EXPECT_FALSE(win.verdict().has_value());
  win.add(kMate - 7);  // mate scores count
  EXPECT_EQ(win.verdict(), Result::kWhiteWins);
  win.add(499);  // one score short of the bound breaks the run
  EXPECT_FALSE(win.verdict().has_value());
}

TEST(DatagenWinAdjudicator, DirectionChangeRestartsTheRun) {
  WinAdjudicator win({300, 2, true});
  win.add(400);
  win.add(-400);
  EXPECT_FALSE(win.verdict().has_value());
  win.add(-300);
  EXPECT_EQ(win.verdict(), Result::kBlackWins);
}

TEST(DatagenWinAdjudicator, ZeroPliesSwitchesItOff) {
  WinAdjudicator win({100, 0, true});
  for (int i = 0; i < 10; ++i) win.add(kMate - 1);
  EXPECT_FALSE(win.verdict().has_value());
}

// Settings for real games. R, B and the other values are test values, not the pilot's (D-030).
GameSettings test_settings(std::uint64_t nodes) {
  GameSettings settings{};
  settings.evaluator = Evaluator::kHce;
  settings.nodes = nodes;
  settings.depth = kMaxDepth;
  settings.random_plies = 8;
  settings.balance_bound = 300;
  settings.opening_attempts = 10;
  settings.max_fullmove = 254;
  settings.win = {1000, 4, false};
  settings.filter = {8};
  return settings;
}

TEST(DatagenGameSettings, Valid) {
  EXPECT_TRUE(test_settings(200).valid());
  auto broken = [](auto change) {
    GameSettings settings = test_settings(200);
    change(settings);
    return settings.valid();
  };
  EXPECT_FALSE(broken([](GameSettings& s) { s.nodes = 0; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.depth = 0; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.depth = kMaxDepth + 1; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.random_plies = -1; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.balance_bound = -1; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.opening_attempts = 0; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.max_fullmove = 0; }));
  // Below 255 full moves (D-030): at most 254.
  EXPECT_FALSE(broken([](GameSettings& s) { s.max_fullmove = 255; }));
  EXPECT_TRUE(broken([](GameSettings& s) { s.max_fullmove = 254; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.win.plies = -1; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.win = {0, 2, true}; }));
  EXPECT_FALSE(broken([](GameSettings& s) { s.filter.min_ply = 7; }));
  EXPECT_TRUE(broken([](GameSettings& s) { s.win = {0, 0, false}; }));
}

GameRecord run(std::uint64_t run_seed, std::uint64_t index, const GameSettings& settings) {
  TranspositionTable tt(1);
  return play_game(run_seed, index, settings, tt);
}

// Text form of everything a game produced, for comparisons and the golden hash.
std::string describe(const GameRecord& game) {
  std::string text = "game " + std::to_string(game.index) + " seed " + std::to_string(game.seed) +
                     " status " + to_string(game.status) + " openings " +
                     std::to_string(game.opening_attempts) + " opening-score " +
                     (game.opening_score ? std::to_string(*game.opening_score) : "-");
  if (game.ending) {
    text += std::string(" end ") + to_string(game.ending->termination) + " result " +
            std::to_string(static_cast<int>(game.ending->result));
  }
  if (game.win_audit) {
    text += " win-audit " + std::to_string(game.win_audit->ply) + " " +
            std::to_string(static_cast<int>(game.win_audit->result));
  }
  text += "\n";
  for (const Ply& ply : game.plies) {
    text += Position::to_uci(ply.move) + (ply.random ? " r " : " s ") + std::to_string(ply.score) +
            " " + std::to_string(ply.depth) + " " + std::to_string(ply.nodes) + " " +
            to_string(ply.verdict) + " " + std::to_string(ply.fallback_nodes) + "\n";
  }
  return text;
}

std::uint64_t fnv1a(const std::string& text) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const char c : text) {
    hash ^= static_cast<unsigned char>(c);
    hash *= 1099511628211ULL;
  }
  return hash;
}

TEST(DatagenGame, SameSeedGivesTheSameGame) {
  const GameSettings settings = test_settings(300);
  const GameRecord first = run(7, 3, settings);
  ASSERT_EQ(first.status, GameStatus::kFinished);
  // A table that is not new: it is cleared before every search, so the game cannot differ.
  TranspositionTable used(1);
  (void)play_game(7, 1, settings, used);
  const GameRecord second = play_game(7, 3, settings, used);
  EXPECT_EQ(describe(second), describe(first));
  EXPECT_EQ(first.index, 3U);
  EXPECT_EQ(first.seed, game_seed(7, 3));
}

TEST(DatagenGame, OtherSeedGivesAnotherGame) {
  const GameSettings settings = test_settings(300);
  const std::string base = describe(run(7, 3, settings));
  EXPECT_NE(describe(run(7, 4, settings)), base);
  EXPECT_NE(describe(run(8, 3, settings)), base);
}

// Replays a finished game: every move is legal, random plies come first and are dropped as early,
// each searched label equals a fresh search with a new table and the filter's verdict, and the
// final position ends the game as recorded. This is the check the engine sample check of the
// checker repeats over UCI. A label without a completed iteration is followed by the move of a
// fresh depth-1 search with no node limit (D-032); at 300 nodes these games have some.
TEST(DatagenGame, LabelsMatchFreshSearches) {
  const GameSettings settings = test_settings(300);
  int fallbacks = 0;
  for (std::uint64_t index = 0; index < 2; ++index) {
    SCOPED_TRACE(::testing::Message() << "game " << index);
    const GameRecord game = run(11, index, settings);
    ASSERT_EQ(game.status, GameStatus::kFinished);
    ASSERT_TRUE(game.ending.has_value());
    ASSERT_GT(game.plies.size(), static_cast<std::size_t>(settings.random_plies));
    Position pos = Position::startpos();
    for (std::size_t i = 0; i < game.plies.size(); ++i) {
      const Ply& ply = game.plies[i];
      const int index_in_game = static_cast<int>(i);
      SCOPED_TRACE(::testing::Message() << "ply " << i << " " << pos.fen());
      ASSERT_FALSE(game_end(pos, std::nullopt, settings.max_fullmove).has_value());
      ASSERT_TRUE(pos.parse_uci(Position::to_uci(ply.move)).has_value());
      EXPECT_EQ(ply.random, index_in_game < settings.random_plies);
      if (ply.random) {
        EXPECT_EQ(ply.verdict, Verdict::kEarlyPly);
        EXPECT_EQ(ply.score, 0);
      } else {
        TranspositionTable fresh(1);
        SearchLimits limits;
        limits.nodes = settings.nodes;
        limits.depth = settings.depth;
        limits.evaluator = settings.evaluator;
        const SearchResult found = search(pos, limits, fresh);
        if (found.depth > 0) {
          EXPECT_EQ(ply.move, found.best_move);
          EXPECT_EQ(ply.fallback_nodes, 0U);
        } else {
          ++fallbacks;
          TranspositionTable fresh_again(1);
          SearchLimits depth_one;
          depth_one.depth = 1;
          depth_one.evaluator = settings.evaluator;
          const SearchResult fallback = search(pos, depth_one, fresh_again);
          EXPECT_EQ(fallback.depth, 1);
          EXPECT_EQ(ply.move, fallback.best_move);
          EXPECT_EQ(ply.fallback_nodes, fallback.nodes);
          EXPECT_GT(ply.fallback_nodes, settings.nodes);
          EXPECT_NE(ply.verdict, Verdict::kKept);
        }
        EXPECT_EQ(ply.score, found.score);
        EXPECT_EQ(ply.depth, found.depth);
        EXPECT_EQ(ply.nodes, found.nodes);
        EXPECT_EQ(ply.verdict, classify(pos, index_in_game, found, settings.filter));
      }
      pos.make(ply.move);
    }
    EXPECT_EQ(game_end(pos, std::nullopt, settings.max_fullmove), game.ending);
    // The opening score is the label of the first searched position.
    ASSERT_TRUE(game.opening_score.has_value());
    EXPECT_EQ(*game.opening_score,
              game.plies[static_cast<std::size_t>(settings.random_plies)].score);
    EXPECT_LE(std::abs(*game.opening_score), settings.balance_bound);
  }
  // The fallback branch above ran.
  EXPECT_GE(fallbacks, 1);
}

// A position in which depth 1 needs more than 5,000 nodes: quiescence searches every capture with
// no pruning (D-015), and many pieces are attacked. From a selfplay game at 5,000 nodes with the
// tuned tables, where the search completed no iteration and the depth-1 fallback chose the move.
// The position of D-032 no longer serves: with these tables its depth 1 fits into the budget.
constexpr const char* kDepthOneOverBudget =
    "r1b1kb1r/p4ppp/2p4n/1B1pn3/1P2P3/5PqP/P1PK2P1/RNBQ2NR w kq - 0 11";

TEST(DatagenGame, FallbackSearchesDepthOneWhenTheBudgetCompletesNone) {
  std::optional<Position> pos = Position::from_fen(kDepthOneOverBudget);
  ASSERT_TRUE(pos.has_value());
  const GameSettings settings = test_settings(5000);
  // Preconditions: at 5,000 nodes no iteration completes, and depth 1 alone needs more.
  TranspositionTable tt(1);
  SearchLimits budget;
  budget.nodes = 5000;
  budget.evaluator = settings.evaluator;
  const SearchResult over = search(*pos, budget, tt);
  ASSERT_EQ(over.depth, 0);
  tt.clear();
  SearchLimits depth_one;
  depth_one.depth = 1;
  depth_one.evaluator = settings.evaluator;
  const SearchResult one = search(*pos, depth_one, tt);
  ASSERT_EQ(one.depth, 1);
  ASSERT_GT(one.nodes, 5000U);
  MoveList moves;
  pos->legal_moves(moves);
  ASSERT_NE(one.best_move, moves[0]);

  TranspositionTable used(1);
  const LabelSearch searched = search_label(*pos, settings, used);
  std::printf("label depth %d nodes %llu, fallback move %s nodes %llu, first legal move %s\n",
              searched.label.depth, static_cast<unsigned long long>(searched.label.nodes),
              Position::to_uci(searched.move).c_str(),
              static_cast<unsigned long long>(searched.fallback_nodes),
              Position::to_uci(moves[0]).c_str());
  // The label stays the search at the run's limits; only the move comes from the fallback.
  EXPECT_EQ(searched.label.depth, 0);
  EXPECT_EQ(searched.label.score, over.score);
  EXPECT_EQ(searched.label.nodes, over.nodes);
  EXPECT_EQ(searched.move, one.best_move);
  EXPECT_EQ(searched.fallback_nodes, one.nodes);
  EXPECT_EQ(pos->fen(), kDepthOneOverBudget);
}

TEST(DatagenGame, NoFallbackWhenAnIterationCompletes) {
  Position pos = Position::startpos();
  TranspositionTable tt(1);
  const LabelSearch searched = search_label(pos, test_settings(5000), tt);
  EXPECT_GT(searched.label.depth, 0);
  EXPECT_EQ(searched.move, searched.label.best_move);
  EXPECT_EQ(searched.fallback_nodes, 0U);
}

TEST(DatagenGame, MoveCapDropsTheGame) {
  GameSettings settings = test_settings(200);
  settings.random_plies = 2;
  settings.filter.min_ply = 2;
  settings.max_fullmove = 3;
  const GameRecord game = run(5, 0, settings);
  EXPECT_EQ(game.status, GameStatus::kMoveCap);
  ASSERT_TRUE(game.ending.has_value());
  EXPECT_EQ(game.ending->termination, Termination::kMoveCap);
  // Positions with fullmove 1 to 3 are plies 0 to 5; the seventh position has fullmove 4.
  EXPECT_EQ(game.plies.size(), 6U);
}

// A balance bound of 0 rejects every opening whose score is not exactly 0, so with one attempt
// most games are skipped; a large bound accepts the first opening.
TEST(DatagenGame, BalanceCheck) {
  GameSettings settings = test_settings(200);
  settings.balance_bound = kMate;
  const GameRecord accepted = run(13, 0, settings);
  EXPECT_EQ(accepted.opening_attempts, 1);
  EXPECT_EQ(accepted.status, GameStatus::kFinished);

  settings.balance_bound = 0;
  settings.opening_attempts = 3;
  int rejected = 0;
  for (std::uint64_t index = 0; index < 4; ++index) {
    const GameRecord game = run(13, index, settings);
    ASSERT_GE(game.opening_attempts, 1);
    ASSERT_LE(game.opening_attempts, 3);
    ASSERT_TRUE(game.opening_score.has_value());
    if (game.status == GameStatus::kOpeningRejected) {
      ++rejected;
      EXPECT_EQ(game.opening_attempts, 3);
      EXPECT_TRUE(game.plies.empty());
      EXPECT_FALSE(game.ending.has_value());
      EXPECT_NE(*game.opening_score, 0);
    } else {
      EXPECT_EQ(*game.opening_score, 0);
    }
  }
  EXPECT_GT(rejected, 0);
}

// A balance search that completed no iteration has a meaningless score of 0, so it shows nothing
// about the balance: the opening is drawn again. With one node per search no iteration completes.
TEST(DatagenGame, BalanceSearchWithoutDepthRejectsTheOpening) {
  GameSettings settings = test_settings(1);
  settings.balance_bound = kMate;
  settings.opening_attempts = 3;
  TranspositionTable tt(1);
  Position probe = Position::startpos();
  SearchLimits limits;
  limits.nodes = 1;
  ASSERT_EQ(search(probe, limits, tt).depth, 0);

  const GameRecord game = run(13, 0, settings);
  EXPECT_EQ(game.status, GameStatus::kOpeningRejected);
  EXPECT_EQ(game.opening_attempts, 3);
  EXPECT_TRUE(game.plies.empty());
  EXPECT_FALSE(game.ending.has_value());
}

// In audit mode the game plays on past the point where the win rule holds; enforced, the same game
// stops there with the rule's verdict, and the moves up to that point are the same.
TEST(DatagenGame, WinAdjudicationAuditAndEnforce) {
  GameSettings settings = test_settings(300);
  settings.win = {150, 2, false};
  const GameRecord audit = run(17, 0, settings);
  ASSERT_TRUE(audit.win_audit.has_value());
  ASSERT_TRUE(audit.ending.has_value());
  EXPECT_NE(audit.ending->termination, Termination::kWinAdjudication);
  const auto stop = static_cast<std::size_t>(audit.win_audit->ply);
  EXPECT_GT(audit.plies.size(), stop);

  settings.win.enforce = true;
  const GameRecord enforced = run(17, 0, settings);
  ASSERT_TRUE(enforced.ending.has_value());
  EXPECT_EQ(enforced.ending->termination, Termination::kWinAdjudication);
  EXPECT_EQ(enforced.ending->result, audit.win_audit->result);
  EXPECT_FALSE(enforced.win_audit.has_value());
  ASSERT_EQ(enforced.plies.size(), stop);
  for (std::size_t i = 0; i < stop; ++i) EXPECT_EQ(enforced.plies[i].move, audit.plies[i].move);
}

// Golden hash of a four-game run at 200 nodes per move. It must be the same on all three CI builds
// (two operating systems, three compilers and SIMD settings), which shows that the generator, the
// range mapping and the search give the same games everywhere. Like the bench signature it changes
// with any change to search or evaluation, and the pull request making that change updates it.
TEST(DatagenGame, GoldenHashOfAFourGameRun) {
  const GameSettings settings = test_settings(200);
  std::string text;
  int fallbacks = 0;
  for (std::uint64_t index = 0; index < 4; ++index) {
    const GameRecord game = run(20261224, index, settings);
    text += describe(game);
    for (const Ply& ply : game.plies) fallbacks += ply.fallback_nodes > 0 ? 1 : 0;
    std::printf("game %llu status %s plies %zu end %s result %d hash %016llx\n",
                static_cast<unsigned long long>(index), to_string(game.status), game.plies.size(),
                game.ending ? to_string(game.ending->termination) : "-",
                game.ending ? static_cast<int>(game.ending->result) : -1,
                static_cast<unsigned long long>(fnv1a(describe(game))));
  }
  const std::uint64_t hash = fnv1a(text);
  std::printf("depth-1 fallbacks in the four games: %d\n", fallbacks);
  std::printf("datagen golden hash: %016llx\n", static_cast<unsigned long long>(hash));
  EXPECT_EQ(hash, 0x447bee0cafd89257ULL);
}

}  // namespace
}  // namespace engine::datagen
