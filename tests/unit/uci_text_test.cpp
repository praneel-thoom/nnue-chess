// Parsing and formatting of the UCI loop. Expected values were worked out by hand from the rules in
// docs/decisions.md D-021, not taken from the engine.
#include "uci/uci_text.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/score.hpp"
#include "search/tt.hpp"

namespace engine::uci {
namespace {

constexpr const char* kStartFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

TEST(UciText, FormatScore) {
  EXPECT_EQ(format_score(37), "cp 37");
  EXPECT_EQ(format_score(-250), "cp -250");
  EXPECT_EQ(format_score(0), "cp 0");
  EXPECT_EQ(format_score(kMate - 1), "mate 1");
  EXPECT_EQ(format_score(kMate - 3), "mate 2");
  EXPECT_EQ(format_score(kMate - 5), "mate 3");
  EXPECT_EQ(format_score(-(kMate - 2)), "mate -1");
  EXPECT_EQ(format_score(-(kMate - 4)), "mate -2");
  EXPECT_EQ(format_score(-kMate), "mate 0");
  EXPECT_EQ(format_score(kMate - kMaxPly), "mate 64");
  EXPECT_EQ(format_score(-(kMate - kMaxPly)), "mate -64");
  EXPECT_EQ(format_score(31871), "cp 31871");
  EXPECT_EQ(format_score(-31871), "cp -31871");
}

TEST(UciText, TimeBudget) {
  EXPECT_EQ(time_budget_ms(60000, 0, 0), 2000);
  EXPECT_EQ(time_budget_ms(60000, 1000, 0), 2500);
  EXPECT_EQ(time_budget_ms(10000, 100, 0), 383);
  EXPECT_EQ(time_budget_ms(1000, 0, 1), 950);
  EXPECT_EQ(time_budget_ms(30, 0, 0), 1);
  EXPECT_EQ(time_budget_ms(100, 1000, 0), 50);
  EXPECT_EQ(time_budget_ms(60000, 0, 10), 6000);
  // movestogo above 30 counts as 30.
  EXPECT_EQ(time_budget_ms(60000, 0, 40), 2000);
  // A negative clock, which some interfaces send after a flag fall, still gives a move.
  EXPECT_EQ(time_budget_ms(-5, 0, 0), 1);
  // Huge values must not overflow: capped at the remaining time minus 50.
  const std::int64_t huge = std::int64_t{1} << 62;
  EXPECT_GT(time_budget_ms(huge, huge, 1), 0);
}

GoParams go(const char* args) {
  const auto parsed = parse_go(args);
  EXPECT_TRUE(std::holds_alternative<GoParams>(parsed)) << args;
  if (!std::holds_alternative<GoParams>(parsed)) return {};
  return std::get<GoParams>(parsed);
}

bool go_fails(const char* args) {
  return std::holds_alternative<ParseError>(parse_go(args));
}

TEST(UciText, GoTokens) {
  EXPECT_EQ(go("depth 5").depth, 5);
  EXPECT_EQ(go("nodes 12345").nodes, 12345U);
  EXPECT_EQ(go("movetime 50").movetime, 50);
  EXPECT_TRUE(go("infinite").infinite);
  const GoParams clock = go("wtime 1000 btime 2000 winc 10 binc 20 movestogo 7");
  EXPECT_EQ(clock.wtime, 1000);
  EXPECT_EQ(clock.btime, 2000);
  EXPECT_EQ(clock.winc, 10);
  EXPECT_EQ(clock.binc, 20);
  EXPECT_EQ(clock.movestogo, 7);
  EXPECT_FALSE(clock.depth.has_value());
  EXPECT_FALSE(clock.infinite);

  const GoParams all = go("depth 3 nodes 100 movetime 20");
  EXPECT_EQ(all.depth, 3);
  EXPECT_EQ(all.nodes, 100U);
  EXPECT_EQ(all.movetime, 20);

  const GoParams bare = go("");
  EXPECT_FALSE(bare.depth.has_value());
  EXPECT_FALSE(bare.nodes.has_value());
  EXPECT_FALSE(bare.infinite);
}

TEST(UciText, GoClamps) {
  EXPECT_EQ(go("depth 0").depth, 1);
  EXPECT_EQ(go("depth -3").depth, 1);
  EXPECT_EQ(go("depth 500").depth, kMaxDepth);
  EXPECT_EQ(go("nodes 0").nodes, 1U);
}

TEST(UciText, GoIgnoresUnsupportedTokens) {
  const GoParams p = go("ponder searchmoves e2e4 d2d4 depth 4 mate 3 foo");
  EXPECT_EQ(p.depth, 4);
  EXPECT_EQ(p.ignored, (std::vector<std::string>{"ponder", "searchmoves", "mate", "foo"}));
}

TEST(UciText, GoRejectsBadNumbers) {
  EXPECT_TRUE(go_fails("depth x"));
  EXPECT_TRUE(go_fails("depth"));
  EXPECT_TRUE(go_fails("nodes 12a"));
  EXPECT_TRUE(go_fails("movetime +5"));
  EXPECT_TRUE(go_fails("wtime 99999999999999999999999"));
}

TEST(UciText, PlanGoMapsTheEvaluatorAndLimits) {
  const GoPlan hce = plan_go(go("depth 3"), Color::WHITE, Evaluator::kHce);
  EXPECT_EQ(hce.limits.depth, 3);
  EXPECT_EQ(hce.limits.evaluator, Evaluator::kHce);
  EXPECT_FALSE(hce.deadline_ms.has_value());
  EXPECT_FALSE(hce.infinite);
  EXPECT_EQ(hce.limits.stop, nullptr);

  const GoPlan material = plan_go(go("nodes 7"), Color::BLACK, Evaluator::kMaterial);
  EXPECT_EQ(material.limits.evaluator, Evaluator::kMaterial);
  EXPECT_EQ(material.limits.nodes, 7U);
  EXPECT_EQ(material.limits.depth, kMaxDepth);
  EXPECT_FALSE(material.infinite);
}

TEST(UciText, PlanGoDeadlines) {
  EXPECT_EQ(plan_go(go("movetime 50"), Color::WHITE, Evaluator::kHce).deadline_ms, 50);
  // The side to move's own clock.
  const GoParams clock = go("wtime 60000 btime 10000 winc 1000 binc 100");
  EXPECT_EQ(plan_go(clock, Color::WHITE, Evaluator::kHce).deadline_ms, 2500);
  EXPECT_EQ(plan_go(clock, Color::BLACK, Evaluator::kHce).deadline_ms, 383);
  // The smaller of movetime and the clock budget.
  EXPECT_EQ(plan_go(go("wtime 60000 movetime 700"), Color::WHITE, Evaluator::kHce).deadline_ms,
            700);
  EXPECT_EQ(plan_go(go("wtime 60000 movetime 7000"), Color::WHITE, Evaluator::kHce).deadline_ms,
            2000);
  EXPECT_EQ(plan_go(go("wtime 1000 movestogo 1"), Color::WHITE, Evaluator::kHce).deadline_ms, 950);
  EXPECT_FALSE(plan_go(clock, Color::WHITE, Evaluator::kHce).infinite);
  // Capped at 2^40 ms, so that the timer's now() + deadline cannot overflow.
  EXPECT_EQ(plan_go(go("movetime 9223372036854775807"), Color::WHITE, Evaluator::kHce).deadline_ms,
            std::int64_t{1} << 40);
}

TEST(UciText, PlanGoInfiniteMode) {
  EXPECT_TRUE(plan_go(go(""), Color::WHITE, Evaluator::kHce).infinite);
  EXPECT_TRUE(plan_go(go("infinite"), Color::WHITE, Evaluator::kHce).infinite);
  EXPECT_TRUE(plan_go(go("ponder"), Color::WHITE, Evaluator::kHce).infinite);
  EXPECT_TRUE(plan_go(go("infinite depth 4"), Color::WHITE, Evaluator::kHce).infinite);
  EXPECT_FALSE(plan_go(go("depth 4"), Color::WHITE, Evaluator::kHce).infinite);
  EXPECT_FALSE(plan_go(go("movetime 10"), Color::WHITE, Evaluator::kHce).infinite);
}

Position position(const char* args) {
  auto parsed = parse_position(args);
  EXPECT_TRUE(std::holds_alternative<Position>(parsed)) << args;
  if (!std::holds_alternative<Position>(parsed)) return Position::startpos();
  return std::get<Position>(std::move(parsed));
}

std::string position_error(const char* args) {
  const auto parsed = parse_position(args);
  if (!std::holds_alternative<ParseError>(parsed)) return "";
  return std::get<ParseError>(parsed).message;
}

TEST(UciText, PositionStartpos) {
  EXPECT_EQ(position("startpos").fen(), kStartFen);
  EXPECT_EQ(position("startpos moves e2e4 e7e5").fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
  // "moves" with nothing after it is the start position.
  EXPECT_EQ(position("startpos moves").fen(), kStartFen);
  // Extra spaces and a trailing carriage return are tolerated.
  EXPECT_EQ(position("  startpos   moves  e2e4\r").fen(),
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
}

TEST(UciText, PositionFen) {
  EXPECT_EQ(position("fen 4k3/8/8/8/8/8/8/K2R4 w - - 0 1").fen(), "4k3/8/8/8/8/8/8/K2R4 w - - 0 1");
  // Four fields: the clocks default to 0 and 1.
  EXPECT_EQ(position("fen 4k3/8/8/8/8/8/8/K2R4 w - -").fen(), "4k3/8/8/8/8/8/8/K2R4 w - - 0 1");
  EXPECT_EQ(position("fen 4k3/8/8/8/8/8/8/K2R4 w - - 3 9 moves d1d2 e8e7").fen(),
            "8/4k3/8/8/8/8/3R4/K7 w - - 5 10");
  EXPECT_EQ(position("fen 4k3/8/8/8/8/8/8/K2R4 w - - moves d1d2").fen(),
            "4k3/8/8/8/8/8/3R4/K7 b - - 1 1");
}

TEST(UciText, PositionKeepsTheHistory) {
  Position pos = position("startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8");
  EXPECT_EQ(pos.fen(), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5");
  EXPECT_TRUE(pos.is_repetition(0));
  Position once = position("startpos moves g1f3 g8f6 f3g1 f6g8");
  EXPECT_FALSE(once.is_repetition(0));
  EXPECT_TRUE(once.occurred_before());
}

TEST(UciText, PositionErrors) {
  EXPECT_NE(position_error("startpos moves e2e4 e2e4").find("e2e4"), std::string::npos);
  EXPECT_NE(position_error("startpos moves e2e5").find("e2e5"), std::string::npos);
  EXPECT_NE(position_error("fen 4k3/8/8/8/8/8/8/K2R4 w - - 0").find("fen"), std::string::npos);
  EXPECT_NE(position_error("fen 4k3/9/8/8/8/8/8/K2R4 w - - 0 1").find("fen"), std::string::npos);
  EXPECT_FALSE(position_error("fen").empty());
  EXPECT_FALSE(position_error("").empty());
  EXPECT_FALSE(position_error("startpos e2e4").empty());
  EXPECT_FALSE(position_error("somewhere").empty());
}

OptionValue option(const char* args) {
  return parse_setoption(args);
}

TEST(UciText, SetoptionHash) {
  for (const char* args : {"name Hash value 32", "name hash value 32", "name HASH value 32"}) {
    const OptionValue v = option(args);
    ASSERT_TRUE(std::holds_alternative<HashOption>(v)) << args;
    EXPECT_EQ(std::get<HashOption>(v).mebibytes, 32);
  }
  EXPECT_EQ(std::get<HashOption>(option("name Hash value 1")).mebibytes, 1);
  EXPECT_EQ(std::get<HashOption>(option("name Hash value 1024")).mebibytes, 1024);
  for (const char* args :
       {"name Hash", "name Hash value", "name Hash value 0", "name Hash value 1025",
        "name Hash value abc", "name Hash value -1", "name Hash value 99999999999999999999"}) {
    EXPECT_TRUE(std::holds_alternative<ParseError>(option(args))) << args;
  }
}

TEST(UciText, SetoptionEvaluator) {
  const auto evaluator_of = [](const char* args) {
    const OptionValue v = parse_setoption(args);
    EXPECT_TRUE(std::holds_alternative<EvaluatorOption>(v)) << args;
    return std::holds_alternative<EvaluatorOption>(v) ? std::get<EvaluatorOption>(v).evaluator
                                                      : Evaluator::kHce;
  };
  EXPECT_EQ(evaluator_of("name Evaluator value Material"), Evaluator::kMaterial);
  EXPECT_EQ(evaluator_of("name Evaluator value material"), Evaluator::kMaterial);
  EXPECT_EQ(evaluator_of("name evaluator value HCE"), Evaluator::kHce);
  EXPECT_EQ(evaluator_of("name Evaluator value hce"), Evaluator::kHce);
  for (const char* args : {"name Evaluator value NNUE", "name Evaluator", "name Evaluator value"}) {
    EXPECT_TRUE(std::holds_alternative<ParseError>(option(args))) << args;
  }
}

TEST(UciText, SetoptionPvs) {
  const auto pvs_of = [](const char* args) -> std::optional<bool> {
    const OptionValue v = parse_setoption(args);
    if (!std::holds_alternative<PvsOption>(v)) return std::nullopt;
    return std::get<PvsOption>(v).on;
  };
  EXPECT_EQ(pvs_of("name PVS value true"), true);
  EXPECT_EQ(pvs_of("name PVS value false"), false);
  EXPECT_EQ(pvs_of("name pvs value TRUE"), true);
  for (const char* args : {"name PVS", "name PVS value", "name PVS value 1", "name PVS value on"}) {
    EXPECT_TRUE(std::holds_alternative<ParseError>(option(args))) << args;
  }
}

TEST(UciText, SetoptionNullMove) {
  const auto null_move_of = [](const char* args) -> std::optional<bool> {
    const OptionValue v = parse_setoption(args);
    if (!std::holds_alternative<NullMoveOption>(v)) return std::nullopt;
    return std::get<NullMoveOption>(v).on;
  };
  EXPECT_EQ(null_move_of("name NullMove value true"), true);
  EXPECT_EQ(null_move_of("name NullMove value false"), false);
  EXPECT_EQ(null_move_of("name nullmove value TRUE"), true);
  for (const char* args : {"name NullMove", "name NullMove value", "name NullMove value 1",
                           "name NullMove value on", "name Null Move value true"}) {
    EXPECT_TRUE(std::holds_alternative<ParseError>(option(args))) << args;
  }
}

TEST(UciText, SetoptionLmr) {
  const auto lmr_of = [](const char* args) -> std::optional<bool> {
    const OptionValue v = parse_setoption(args);
    if (!std::holds_alternative<LmrOption>(v)) return std::nullopt;
    return std::get<LmrOption>(v).on;
  };
  EXPECT_EQ(lmr_of("name LMR value true"), true);
  EXPECT_EQ(lmr_of("name LMR value false"), false);
  EXPECT_EQ(lmr_of("name lmr value TRUE"), true);
  for (const char* args : {"name LMR", "name LMR value", "name LMR value 1", "name LMR value on",
                           "name L MR value true"}) {
    EXPECT_TRUE(std::holds_alternative<ParseError>(option(args))) << args;
  }
}

TEST(UciText, SetoptionAspiration) {
  const auto aspiration_of = [](const char* args) -> std::optional<bool> {
    const OptionValue v = parse_setoption(args);
    if (!std::holds_alternative<AspirationOption>(v)) return std::nullopt;
    return std::get<AspirationOption>(v).on;
  };
  EXPECT_EQ(aspiration_of("name Aspiration value true"), true);
  EXPECT_EQ(aspiration_of("name Aspiration value false"), false);
  EXPECT_EQ(aspiration_of("name aspiration value TRUE"), true);
  for (const char* args : {"name Aspiration", "name Aspiration value", "name Aspiration value 1",
                           "name Aspiration value on", "name Aspiration Windows value true"}) {
    EXPECT_TRUE(std::holds_alternative<ParseError>(option(args))) << args;
  }
}

TEST(UciText, SetoptionUnknown) {
  for (const char* args : {"name Foo value 3", "name", "", "Hash value 3", "name Clear Hash"}) {
    EXPECT_TRUE(std::holds_alternative<ParseError>(option(args))) << args;
  }
}

TEST(UciText, OptionLines) {
  EXPECT_EQ(option_lines(), (std::vector<std::string>{
                                "option name Hash type spin default 16 min 1 max 1024",
                                "option name Evaluator type combo default HCE var HCE var Material",
                                "option name PVS type check default true",
                                "option name NullMove type check default true",
                                "option name LMR type check default true",
                                "option name Aspiration type check default false"}));
}

// The size that `info string Hash` reports is the size the table allocates for the request.
TEST(UciText, HashReportMatchesTheTable) {
  EXPECT_EQ(TranspositionTable::bucket_count(1) * 64 / (1U << 20), 1U);
  EXPECT_EQ(TranspositionTable::bucket_count(3) * 64 / (1U << 20), 2U);
  EXPECT_EQ(TranspositionTable::bucket_count(1024) * 64 / (1U << 20), 1024U);
}

TEST(UciText, SplitWords) {
  EXPECT_EQ(split_words("  go  depth\t3\r"), (std::vector<std::string>{"go", "depth", "3"}));
  EXPECT_TRUE(split_words("").empty());
  EXPECT_TRUE(split_words(" \r\n").empty());
}

}  // namespace
}  // namespace engine::uci
