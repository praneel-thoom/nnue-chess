// The datagen position filter (INV-D3; src/datagen/filter.hpp). One test per rule on hand-chosen
// positions, each next to a position that differs only in that rule and is kept, so a test fails
// both if its rule is removed and if the rule drops too much.
#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <string_view>

#include "board/position.hpp"
#include "datagen/filter.hpp"
#include "search/score.hpp"
#include "search/search.hpp"

namespace engine::datagen {
namespace {

constexpr FilterSettings kSettings{8};
// A ply at or above the early-ply bound, so that rule does not interfere.
constexpr int kLatePly = 20;

Position parse(std::string_view fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? *pos : Position::startpos();
}

Position after(std::string_view moves) {
  Position pos = Position::startpos();
  std::string text;
  for (const char c : std::string(moves) + " ") {
    if (c != ' ') {
      text += c;
      continue;
    }
    if (text.empty()) continue;
    const std::optional<Move> move = pos.parse_uci(text);
    EXPECT_TRUE(move.has_value()) << text;
    if (move.has_value()) pos.make(*move);
    text.clear();
  }
  return pos;
}

// A search result whose best move is `uci`, with a completed depth and a plain score.
SearchResult found(const Position& pos, std::string_view uci, int score = 35, int depth = 4) {
  const std::optional<Move> move = pos.parse_uci(uci);
  EXPECT_TRUE(move.has_value()) << uci;
  return SearchResult{move.value_or(Move(Move::NO_MOVE)), score, depth, 5000};
}

Verdict verdict(const Position& pos, std::string_view uci, int score = 35, int depth = 4,
                int ply = kLatePly) {
  return classify(pos, ply, found(pos, uci, score, depth), kSettings);
}

TEST(DatagenFilter, QuietPositionIsKept) {
  const Position pos = after("e2e4 e7e5");
  EXPECT_EQ(verdict(pos, "g1f3"), Verdict::kKept);
  EXPECT_EQ(verdict(pos, "e1e2", -40), Verdict::kKept);
}

TEST(DatagenFilter, SideToMoveInCheck) {
  // The rook on a1 checks the king on e1. Ke2 is quiet, so only the check drops the position.
  EXPECT_EQ(verdict(parse("4k3/8/8/8/8/8/8/r3K3 w - - 0 1"), "e1e2"), Verdict::kInCheck);
  // The same position with the rook off the first rank: no check, kept.
  EXPECT_EQ(verdict(parse("4k3/8/8/8/8/8/r7/4K3 w - - 0 1"), "e1f1"), Verdict::kKept);
}

TEST(DatagenFilter, BestMoveIsACapture) {
  const Position pos = parse("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1");
  EXPECT_EQ(verdict(pos, "e4d5"), Verdict::kNoisyBestMove);
  // The same position with the pawn push as best move is kept.
  EXPECT_EQ(verdict(pos, "e4e5"), Verdict::kKept);
}

TEST(DatagenFilter, BestMoveIsEnPassant) {
  // The en passant target square is empty, so only the move type marks the capture.
  const Position pos = parse("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
  EXPECT_EQ(verdict(pos, "e5d6"), Verdict::kNoisyBestMove);
  EXPECT_EQ(verdict(pos, "e5e6"), Verdict::kKept);
}

TEST(DatagenFilter, BestMoveIsAPromotion) {
  // Promotions without capture, to a queen and under-promotion to a knight.
  const Position pos = parse("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  EXPECT_EQ(verdict(pos, "a7a8q"), Verdict::kNoisyBestMove);
  EXPECT_EQ(verdict(pos, "a7a8n"), Verdict::kNoisyBestMove);
  EXPECT_EQ(verdict(pos, "e1d2"), Verdict::kKept);
}

// The vendored library encodes castling as the king taking its own rook. That is not a capture.
TEST(DatagenFilter, CastlingIsQuiet) {
  const Position pos = parse("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
  EXPECT_EQ(verdict(pos, "e1g1"), Verdict::kKept);
  EXPECT_EQ(verdict(pos, "e1c1"), Verdict::kKept);
}

TEST(DatagenFilter, MateScore) {
  const Position pos = after("e2e4 e7e5");
  EXPECT_EQ(verdict(pos, "g1f3", kMate - 5), Verdict::kMateScore);
  EXPECT_EQ(verdict(pos, "g1f3", -(kMate - 10)), Verdict::kMateScore);
  // The bound itself is a mate score; one below it is the largest kept score.
  EXPECT_EQ(verdict(pos, "g1f3", kMate - kMaxPly), Verdict::kMateScore);
  EXPECT_EQ(verdict(pos, "g1f3", kMate - kMaxPly - 1), Verdict::kKept);
  EXPECT_EQ(verdict(pos, "g1f3", -(kMate - kMaxPly - 1)), Verdict::kKept);
}

TEST(DatagenFilter, EarlyPly) {
  const Position pos = after("e2e4 e7e5");
  EXPECT_EQ(verdict(pos, "g1f3", 35, 4, 0), Verdict::kEarlyPly);
  EXPECT_EQ(verdict(pos, "g1f3", 35, 4, kSettings.min_ply - 1), Verdict::kEarlyPly);
  EXPECT_EQ(verdict(pos, "g1f3", 35, 4, kSettings.min_ply), Verdict::kKept);
}

TEST(DatagenFilter, NoCompletedDepth) {
  const Position pos = after("e2e4 e7e5");
  EXPECT_EQ(verdict(pos, "g1f3", 35, 0), Verdict::kNoDepth);
  EXPECT_EQ(verdict(pos, "g1f3", 35, 1), Verdict::kKept);
}

TEST(DatagenFilter, PositionOccurredBefore) {
  // The knights go out and back: the start position occurs for the second time.
  EXPECT_EQ(verdict(after("g1f3 g8f6 f3g1 f6g8"), "e2e4"), Verdict::kOccurredBefore);
  // The same moves without the return: new positions, kept.
  EXPECT_EQ(verdict(after("g1f3 g8f6"), "e2e4"), Verdict::kKept);
  // The same position as the first, reached without history (from a FEN): kept, since the rule
  // reads the game's history, not the board.
  EXPECT_EQ(verdict(Position::startpos(), "e2e4"), Verdict::kKept);
}

// A position that breaks several rules gets the first in the order of the enumeration.
TEST(DatagenFilter, FirstRuleWins) {
  // In check, best move a capture, mate score, early ply, no depth.
  const Position pos = parse("4k3/8/8/8/8/8/3q4/4K3 w - - 0 1");
  EXPECT_EQ(classify(pos, 0, found(pos, "e1d2", kMate - 3, 0), kSettings), Verdict::kInCheck);
  // Not in check; capture, mate score, early ply, no depth.
  const Position quiet = parse("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1");
  EXPECT_EQ(classify(quiet, 0, found(quiet, "e4d5", kMate - 3, 0), kSettings),
            Verdict::kNoisyBestMove);
  EXPECT_EQ(classify(quiet, 0, found(quiet, "e4e5", kMate - 3, 0), kSettings), Verdict::kMateScore);
  EXPECT_EQ(classify(quiet, 0, found(quiet, "e4e5", 0, 0), kSettings), Verdict::kEarlyPly);
}

TEST(DatagenFilter, Names) {
  EXPECT_STREQ(to_string(Verdict::kKept), "kept");
  EXPECT_STREQ(to_string(Verdict::kInCheck), "in-check");
  EXPECT_STREQ(to_string(Verdict::kNoisyBestMove), "noisy-best-move");
  EXPECT_STREQ(to_string(Verdict::kMateScore), "mate-score");
  EXPECT_STREQ(to_string(Verdict::kEarlyPly), "early-ply");
  EXPECT_STREQ(to_string(Verdict::kNoDepth), "no-depth");
  EXPECT_STREQ(to_string(Verdict::kOccurredBefore), "occurred-before");
}

}  // namespace
}  // namespace engine::datagen
