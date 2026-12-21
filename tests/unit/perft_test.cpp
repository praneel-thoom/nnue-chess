// perft at depth 0, and the output of the UCI perft command.
//
// The expected totals are published counts that tests/oracle/perft_test.cpp also uses. Counts per
// root move are checked only through their sum, since no independent source for them is stored
// here.
#include "board/perft.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "uci/perft_command.hpp"

namespace engine {
namespace {

constexpr const char* kKiwipete =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
constexpr const char* kPos5 = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";

constexpr const char* kUsageError = "info string error: usage: perft <depth> [fen], depth 1 to 8\n";
constexpr const char* kFenError = "info string error: perft: invalid fen\n";

struct Divide {
  std::vector<std::string> moves;
  std::vector<std::uint64_t> counts;
  std::uint64_t total = 0;

  std::uint64_t sum() const {
    std::uint64_t result = 0;
    for (const std::uint64_t count : counts) result += count;
    return result;
  }
  bool has(const std::string& move) const {
    return std::find(moves.begin(), moves.end(), move) != moves.end();
  }
};

// Runs the command and checks that the position is unchanged.
std::string run(Position& pos, const std::string& args) {
  const std::string fen = pos.fen();
  std::istringstream in(args);
  std::ostringstream out;
  perft_command(pos, in, out);
  EXPECT_EQ(pos.fen(), fen) << "the command did not restore the position";
  return out.str();
}

// Reads the output back and writes it again in the documented format. Comparing the two texts
// checks every byte, including the empty line, without storing counts per move.
Divide parse(const std::string& output) {
  Divide divide;
  std::istringstream in(output);
  std::string line;
  while (std::getline(in, line) && !line.empty()) {
    std::istringstream fields(line);
    std::string move;
    std::uint64_t count = 0;
    fields >> move >> count;
    if (!move.empty() && move.back() == ':') move.pop_back();
    divide.moves.push_back(move);
    divide.counts.push_back(count);
  }
  std::string word;
  in >> word >> word >> divide.total;

  std::ostringstream expected;
  for (std::size_t i = 0; i < divide.moves.size(); ++i) {
    expected << divide.moves[i] << ": " << divide.counts[i] << "\n";
  }
  expected << "\nNodes searched: " << divide.total << "\n";
  EXPECT_EQ(output, expected.str());
  return divide;
}

TEST(PerftCount, DepthZeroIsOne) {
  Position pos = Position::startpos();
  EXPECT_EQ(perft(pos, 0), 1U);
}

TEST(PerftCommand, StartposDepth1) {
  Position pos = Position::startpos();
  const Divide divide = parse(run(pos, " 1"));
  EXPECT_EQ(divide.total, 20U);
  EXPECT_EQ(divide.counts, std::vector<std::uint64_t>(20, 1));
  EXPECT_TRUE(std::is_sorted(divide.moves.begin(), divide.moves.end()));
}

TEST(PerftCommand, StartposDepth3) {
  Position pos = Position::startpos();
  const Divide divide = parse(run(pos, " 3"));
  EXPECT_EQ(divide.moves.size(), 20U);
  EXPECT_EQ(divide.total, 8'902U);
  EXPECT_EQ(divide.sum(), divide.total);
  EXPECT_TRUE(std::is_sorted(divide.moves.begin(), divide.moves.end()));
}

TEST(PerftCommand, CastlingIsWrittenAsTheKingMove) {
  auto pos = Position::from_fen(kKiwipete);
  ASSERT_TRUE(pos.has_value());
  const Divide divide = parse(run(*pos, " 2"));
  EXPECT_EQ(divide.moves.size(), 48U);
  EXPECT_TRUE(divide.has("e1g1"));
  EXPECT_TRUE(divide.has("e1c1"));
  EXPECT_EQ(divide.total, 2'039U);
  EXPECT_EQ(divide.sum(), divide.total);
}

TEST(PerftCommand, PromotionsAreSeparateMoves) {
  auto pos = Position::from_fen(kPos5);
  ASSERT_TRUE(pos.has_value());
  const Divide divide = parse(run(*pos, " 1"));
  for (const char* move : {"d7c8b", "d7c8n", "d7c8q", "d7c8r"}) {
    EXPECT_TRUE(divide.has(move)) << move;
  }
  EXPECT_EQ(divide.moves.size(), 44U);
  EXPECT_EQ(divide.total, 44U);
}

// With no legal moves the largest depth returns at once, so this checks that depth 8 is accepted.
TEST(PerftCommand, MaxDepthWithoutLegalMoves) {
  for (const char* fen : {"rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
                          "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"}) {
    SCOPED_TRACE(fen);
    auto pos = Position::from_fen(fen);
    ASSERT_TRUE(pos.has_value());
    EXPECT_EQ(run(*pos, " 8"), "\nNodes searched: 0\n");
  }
}

// run() also checks that the current position is left alone.
TEST(PerftCommand, FenArgumentReplacesTheCurrentPosition) {
  Position pos = Position::startpos();
  const std::string fen = kKiwipete;
  const std::string four_fields = fen.substr(0, fen.size() - std::string(" 0 1").size());
  for (const std::string& args : {" 2 " + fen, " 2 " + four_fields, "  2   " + fen + " \r"}) {
    SCOPED_TRACE("args: \"" + args + "\"");
    const Divide divide = parse(run(pos, args));
    EXPECT_EQ(divide.moves.size(), 48U);
    EXPECT_EQ(divide.total, 2'039U);
    EXPECT_EQ(divide.sum(), divide.total);
  }
}

TEST(PerftCommand, RejectsInvalidFen) {
  Position pos = Position::startpos();
  const std::string fen = kKiwipete;
  // Not a FEN, a FEN with a field too many, and a board without kings.
  for (const std::string& args :
       {std::string(" 2 3"), " 2 " + fen + " x", std::string(" 1 8/8/8/8/8/8/8/8 w - - 0 1")}) {
    SCOPED_TRACE("args: \"" + args + "\"");
    EXPECT_EQ(run(pos, args), kFenError);
  }
  // A bad depth is reported first, whatever follows it.
  EXPECT_EQ(run(pos, " 9 " + fen), kUsageError);
}

// Input piped from a file with Windows line ends leaves a carriage return on each line.
TEST(PerftCommand, SurroundingWhitespaceIsIgnored) {
  Position pos = Position::startpos();
  EXPECT_EQ(parse(run(pos, "  1 \r")).total, 20U);
}

TEST(PerftCommand, RejectsDepthOutside1To8) {
  Position pos = Position::startpos();
  for (const char* args :
       {"", " ", " 0", " 9", " -1", " +2", " x", " 2x", " 99999999999999999999"}) {
    SCOPED_TRACE(std::string("args: \"") + args + "\"");
    EXPECT_EQ(run(pos, args), kUsageError);
  }
}

}  // namespace
}  // namespace engine
