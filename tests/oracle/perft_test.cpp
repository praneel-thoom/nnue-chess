// INV-B1: perft matches published node counts.
//
// The Full counts are the ones fixed in docs/spec.md Section 4.1. The FENs and the Reduced counts
// come from the same published table: https://www.chessprogramming.org/Perft_Results
//
// Reduced runs in CI (label oracle). Full runs locally before a milestone gate (label perft_full).
#include "board/perft.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <ostream>
#include <string>

#include "board/position.hpp"

namespace engine {
namespace {

constexpr const char* kStartpos = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr const char* kKiwipete =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -";
constexpr const char* kPos3 = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
constexpr const char* kPos4 = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
constexpr const char* kPos5 = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
constexpr const char* kPos6 =
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";

struct PerftCase {
  const char* name;
  const char* fen;
  int depth;
  std::uint64_t nodes;
};

std::ostream& operator<<(std::ostream& os, const PerftCase& c) {
  return os << c.name << " depth " << c.depth;
}

std::string case_name(const testing::TestParamInfo<PerftCase>& info) {
  return std::string(info.param.name) + "_d" + std::to_string(info.param.depth);
}

class Perft : public testing::TestWithParam<PerftCase> {};

TEST_P(Perft, MatchesPublishedCount) {
  const PerftCase& c = GetParam();
  auto pos = Position::from_fen(c.fen);
  ASSERT_TRUE(pos.has_value()) << c.fen;
  const std::string fen = pos->fen();

  EXPECT_EQ(perft(*pos, c.depth), c.nodes) << c.fen;
  EXPECT_EQ(pos->fen(), fen) << "perft did not restore the position";
}

// Every depth up to the CI limit, so the shallowest failing depth shows where to look.
constexpr PerftCase kReduced[] = {
    {"startpos", kStartpos, 1, 20},
    {"startpos", kStartpos, 2, 400},
    {"startpos", kStartpos, 3, 8'902},
    {"startpos", kStartpos, 4, 197'281},
    {"kiwipete", kKiwipete, 1, 48},
    {"kiwipete", kKiwipete, 2, 2'039},
    {"kiwipete", kKiwipete, 3, 97'862},
    {"pos3", kPos3, 1, 14},
    {"pos3", kPos3, 2, 191},
    {"pos3", kPos3, 3, 2'812},
    {"pos3", kPos3, 4, 43'238},
    {"pos3", kPos3, 5, 674'624},
    {"pos4", kPos4, 1, 6},
    {"pos4", kPos4, 2, 264},
    {"pos4", kPos4, 3, 9'467},
    {"pos4", kPos4, 4, 422'333},
    {"pos5", kPos5, 1, 44},
    {"pos5", kPos5, 2, 1'486},
    {"pos5", kPos5, 3, 62'379},
    {"pos6", kPos6, 1, 46},
    {"pos6", kPos6, 2, 2'079},
    {"pos6", kPos6, 3, 89'890},
};

constexpr PerftCase kFull[] = {
    {"startpos", kStartpos, 6, 119'060'324}, {"kiwipete", kKiwipete, 5, 193'690'690},
    {"pos3", kPos3, 6, 11'030'083},          {"pos4", kPos4, 5, 15'833'292},
    {"pos5", kPos5, 5, 89'941'194},          {"pos6", kPos6, 5, 164'075'551},
};

// tests/CMakeLists.txt assigns the CTest labels by these two prefixes.
INSTANTIATE_TEST_SUITE_P(Reduced, Perft, testing::ValuesIn(kReduced), case_name);
INSTANTIATE_TEST_SUITE_P(Full, Perft, testing::ValuesIn(kFull), case_name);

}  // namespace
}  // namespace engine
