// Mate suite oracle (spec INV-S2 with INV-S4; docs/decisions.md D-022). Protected.
//
// Every position was composed for this project. The expected distances and key move sets come
// from hand analysis, cross-checked by the exhaustive prover in tests/support/mate_prover.hpp,
// which uses only the board wrapper and reruns on every case under the local label mate_proof.
// No expected value was taken from the search.
//
// Suite/*: every case under both evaluators, with PVS off and on (D-038), and null move pruning,
// late move reductions and aspiration windows off, each run four ways:
//   1. table off, at the depth that a mate in N needs (2N - 1; 2N when mated in N);
//   2. a new 16 MiB table, the same search;
//   3. the same table again, so that stored mate scores are cut off below the root and pass
//      through store and probe conversion;
//   4. for mates in three or more, the same table, the child after the key move and the longest
//      defence at depth 2N - 3: entries stored two plies from the old root are probed at the root.
// NullMove/*: every case again with null move pruning on, the same four runs (D-041).
// Lmr/*: the same with late move reductions on as well, at the depths that they need (D-043).
// Aspiration/*: the runs of Suite/* again with aspiration windows on, at the same depths, since the
// windows prune nothing; and those of Lmr/* with everything on, at the depths that they need
// (D-045).
// Proof/* (local label mate_proof): the prover recomputes every distance and key move set, for
// these cases and for proof_only_cases(), whose searches are too slow for the sanitizer build.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/score.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "support/extra_depth.hpp"
#include "support/mate_prover.hpp"

namespace engine {
namespace {

enum class Kind {
  kMate,       // the side to move mates in n
  kMated,      // the side to move is mated in n
  kStalemate,  // the side to move has no legal move and is not in check
  kTrap,       // mate in n, and some legal move stalemates
  kOnlyMoveStalemates,
};

struct MateCase {
  const char* name;
  const char* fen;
  Kind kind;
  int n;
  // The moves that achieve the expected result: key moves for a mate, longest defences when
  // mated, the only move for kOnlyMoveStalemates; empty for kStalemate.
  std::vector<const char*> best;
  // Key move and longest defence, for the child run (mates in three or more).
  std::vector<const char*> child_line;
  // kTrap only: every legal move that stalemates.
  std::vector<const char*> stalemating;
};

const std::vector<MateCase>& cases() {
  static const std::vector<MateCase> kCases = {
      {"mate1_castling", "8/8/8/7B/2ppp3/2pkp3/8/R3K3 w Q - 0 1", Kind::kMate, 1, {"e1c1"}, {}, {}},
      {"mate1_en_passant",
       "3rkr2/5p2/8/2NpP3/8/8/8/4R2K w - d6 0 1",
       Kind::kMate,
       1,
       {"e5d6"},
       {},
       {}},
      {"mate1_knight_promotion",
       "6br/5Ppk/6pp/8/8/8/8/K7 w - - 0 1",
       Kind::kMate,
       1,
       {"f7f8n"},
       {},
       {}},
      {"mate2_white", "3r2k1/5ppp/8/8/8/8/4Q3/K3R3 w - - 0 1", Kind::kMate, 2, {"e2e8"}, {}, {}},
      {"mate2_black", "6k1/8/8/2b5/3q2n1/8/6PP/5R1K b - - 0 1", Kind::kMate, 2, {"d4g1"}, {}, {}},
      {"mate3_quiet_rook",
       "3k4/8/8/3K4/8/8/8/3R4 w - - 0 1",
       Kind::kMate,
       3,
       {"d5d6"},
       {"d5d6", "d8e8"},
       {}},
      {"mate3_black",
       "8/8/8/1r6/k7/8/8/K7 b - - 0 1",
       Kind::kMate,
       3,
       {"a4b3"},
       {"a4b3", "a1b1"},
       {}},
      {"mate3_promotion",
       "6k1/8/3P1K2/8/8/8/8/8 w - - 0 1",
       Kind::kMate,
       3,
       {"d6d7"},
       {"d6d7", "g8h7"},
       {}},
      {"mate3_bishop_knight",
       "5BN1/7k/4K3/8/8/8/8/8 w - - 0 1",
       Kind::kMate,
       3,
       {"e6f7"},
       {"e6f7", "h7h8"},
       {}},
      {"mate4_promotion",
       "8/5P1k/8/6K1/8/8/8/8 w - - 0 1",
       Kind::kMate,
       4,
       {"g5f6"},
       {"g5f6", "h7h6"},
       {}},
      {"mate4_smothered_black",
       "5rk1/6pp/8/2q5/Q3n3/8/6PP/R6K b - - 0 1",
       Kind::kMate,
       4,
       {"e4f2"},
       {"e4f2", "h1g1"},
       {}},
      // A quiet rook move that cuts the king off on the f-file, then king and rook drive it into
      // the corner.
      {"mate4_rook_cut",
       "8/6k1/8/6K1/8/8/8/R7 w - - 0 1",
       Kind::kMate,
       4,
       {"a1f1"},
       {"a1f1", "g7h7"},
       {}},
      {"mated2", "7k/8/7K/8/8/8/5R2/8 b - - 0 1", Kind::kMated, 2, {"h8g8"}, {}, {}},
      {"mated3", "1k1K4/7R/8/8/8/8/8/8 b - - 0 1", Kind::kMated, 3, {"b8a8"}, {}, {}},
      {"stalemate_at_root", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", Kind::kStalemate, 0, {}, {}, {}},
      // Rg7 stalemates (Kg6 does not: it blocks the rook's file and frees g8); Kf7 mates in two.
      {"stalemate_trap", "7k/8/5K2/8/8/8/8/6R1 w - - 0 1", Kind::kTrap, 2, {"f6f7"}, {}, {"g1g7"}},
      {"only_move_stalemates",
       "8/8/8/8/8/p7/P1Q1p3/K2kb3 b - - 0 1",
       Kind::kOnlyMoveStalemates,
       0,
       {"d1c2"},
       {},
       {}},
  };
  return kCases;
}

// Checked by the prover only (Proof/*): too slow for the search runs in the sanitizer build.
const std::vector<MateCase>& proof_only_cases() {
  static const std::vector<MateCase> kCases = {
      {"mate5_rook",
       "8/6k1/8/5K2/8/8/8/1R6 w - - 0 1",
       Kind::kMate,
       5,
       {"b1b7"},
       {"b1b7", "g7f8"},
       {}},
  };
  return kCases;
}

std::vector<MateCase> all_cases() {
  std::vector<MateCase> all = cases();
  all.insert(all.end(), proof_only_cases().begin(), proof_only_cases().end());
  return all;
}

// A named function, not a lambda: the instantiation macro wraps the generator in a function whose
// parameter is called info, which a lambda parameter of that name shadows (GCC -Wshadow).
std::string case_name(const ::testing::TestParamInfo<MateCase>& param_info) {
  return param_info.param.name;
}

std::string evaluator_name(Evaluator e) {
  return e == Evaluator::kHce ? "HCE" : "material";
}

int expected_score(const MateCase& c) {
  switch (c.kind) {
    case Kind::kMate:
    case Kind::kTrap:
      return kMate - (2 * c.n - 1);
    case Kind::kMated:
      return -(kMate - 2 * c.n);
    case Kind::kStalemate:
    case Kind::kOnlyMoveStalemates:
      break;
  }
  return kDraw;
}

bool has_mate(const MateCase& c) {
  return c.kind == Kind::kMate || c.kind == Kind::kTrap || c.kind == Kind::kMated;
}

// The depths searched. A stalemate after the root's move is seen from depth 2 on: at depth 1 the
// child is scored by quiescence, which does not detect stalemate (D-015).
std::vector<int> depths(const MateCase& c) {
  switch (c.kind) {
    case Kind::kMate:
    case Kind::kTrap:
      return {2 * c.n - 1};
    case Kind::kMated:
      return {2 * c.n};
    case Kind::kStalemate:
      return {1, 3};
    case Kind::kOnlyMoveStalemates:
      break;
  }
  return {2, 3};
}

Position parse(const char* fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.value_or(Position::startpos());
}

void check(const MateCase& c, const SearchResult& r, int depth, const std::string& run) {
  SCOPED_TRACE(run);
  EXPECT_EQ(r.score, expected_score(c));
  if (c.kind == Kind::kStalemate) {
    EXPECT_EQ(r.best_move, Move(Move::NO_MOVE));
    EXPECT_EQ(r.depth, 0);
    return;
  }
  const std::string best = Position::to_uci(r.best_move);
  EXPECT_TRUE(std::find(c.best.begin(), c.best.end(), best) != c.best.end())
      << best << " is not among the expected moves";
  EXPECT_LE(r.depth, depth);
  EXPECT_GE(r.depth, 1);
}

SearchResult run_search(Position& pos, int depth, Evaluator e, SearchFeatures features,
                        TranspositionTable& tt) {
  SearchLimits limits;
  limits.depth = depth;
  limits.evaluator = e;
  limits.features = features;
  return search(pos, limits, tt);
}

// The plies beyond the usual depth that a feature set needs in each run, for one evaluator. `off`
// and `table` can be testing::kNotFound: the exact mate is then not found within kMaxExtraDepth.
struct RunExtra {
  int off = 0;    // run 1
  int table = 0;  // runs 2 and 3
  int child = 0;  // run 4, which starts from the table that runs 2 and 3 filled
  bool operator==(const RunExtra&) const = default;
};

// The depth to search for a pinned extra depth, up to the largest one tried.
int depth_for(int base, int extra) {
  return base + std::min(extra, testing::kMaxExtraDepth);
}

// The exact mate, or, where the pin says that it is not found, the mate one move longer: the
// shorter mate was missed and the longer one ended the search (the stop rule of D-015). The game is
// still won. Pinned exactly, so that a still longer mate fails too.
void check_pinned(const MateCase& c, const SearchResult& r, int depth, int extra,
                  const std::string& run) {
  if (extra != testing::kNotFound) {
    check(c, r, depth, run);
    return;
  }
  SCOPED_TRACE(run + ", pinned as not found");
  EXPECT_EQ(r.score, expected_score(c) - 2);
}

class Suite : public ::testing::TestWithParam<MateCase> {};

void check_suite_case(const MateCase& c, SearchFeatures features, RunExtra material = {},
                      RunExtra hce = {}) {
  for (const Evaluator e : {Evaluator::kMaterial, Evaluator::kHce}) {
    SCOPED_TRACE(evaluator_name(e));
    const RunExtra extra = e == Evaluator::kHce ? hce : material;
    for (const int base : depths(c)) {
      SCOPED_TRACE("base depth " + std::to_string(base));
      Position pos = parse(c.fen);
      TranspositionTable off(0);
      const int depth_off = depth_for(base, extra.off);
      check_pinned(c, run_search(pos, depth_off, e, features, off), depth_off, extra.off,
                   "1: table off");
      TranspositionTable tt(16);
      const int depth = depth_for(base, extra.table);
      check_pinned(c, run_search(pos, depth, e, features, tt), depth, extra.table, "2: new table");
      check_pinned(c, run_search(pos, depth, e, features, tt), depth, extra.table,
                   "3: same table again");
      if (c.child_line.empty()) continue;
      // 4: the child, on the table that still holds the entries of runs 2 and 3.
      for (const char* text : c.child_line) {
        const std::optional<Move> move = pos.parse_uci(text);
        ASSERT_TRUE(move.has_value()) << text;
        pos.make(*move);
      }
      const int child_base = 2 * c.n - 3;
      const int child_depth = child_base + extra.child;
      const SearchResult child = run_search(pos, child_depth, e, features, tt);
      SCOPED_TRACE("4: child " + pos.fen());
      EXPECT_EQ(child.score, kMate - child_base);
      EXPECT_LE(child.depth, child_depth);
    }
  }
}

TEST_P(Suite, FoundWithTheTableOffOnAndRepeated) {
  for (const SearchFeatures features :
       {SearchFeatures{.pvs = false, .null_move = false, .lmr = false, .aspiration = false},
        SearchFeatures{.pvs = true, .null_move = false, .lmr = false, .aspiration = false}}) {
    SCOPED_TRACE(features.pvs ? "PVS on" : "PVS off");
    check_suite_case(GetParam(), features);
  }
}

INSTANTIATE_TEST_SUITE_P(Suite, Suite, ::testing::ValuesIn(cases()), case_name);

// The second suite: the same cases and all four runs, with null move pruning on as well. It may
// find a mate later than the full-width search, so the extra depth was measured first; it is 0 for
// every case with a mate, so the depths are those above (D-041).
class NullMoveSuite : public ::testing::TestWithParam<MateCase> {};

TEST_P(NullMoveSuite, FoundAtTheSameDepth) {
  const MateCase& c = GetParam();
  constexpr SearchFeatures kOn = {
      .pvs = true, .null_move = true, .lmr = false, .aspiration = false};
  if (has_mate(c)) {
    Position pos = parse(c.fen);
    EXPECT_EQ(testing::extra_depths(c.name, pos, depths(c)[0], expected_score(c), kOn),
              (testing::ExtraDepths{0, 0, 0, 0}));
  }
  check_suite_case(c, kOn);
}

INSTANTIATE_TEST_SUITE_P(NullMove, NullMoveSuite, ::testing::ValuesIn(cases()), case_name);

// The third suite: with late move reductions as well. They delay some of these mates, because a
// quiet attacking move below the root is reduced. The extra depths were measured, one per
// configuration, and are pinned exactly (D-043). A case that is not listed needs none.
struct Pin {
  RunExtra material;
  RunExtra hce;
};

const std::map<std::string, Pin>& lmr_pins() {
  // The order is off, table, child.
  static const std::map<std::string, Pin> kPins = {
      {"mate3_quiet_rook", {{1, 1, 0}, {1, 1, 0}}},
      {"mate3_black", {{1, 1, 0}, {0, 0, 0}}},
      {"mate4_promotion", {{1, 1, 0}, {1, 0, 0}}},
      // Known limit: by material with a table, a mate in five is found at depth 9 and ends the
      // search, so the mate in four is not found at any depth limit. An expectation like the
      // others, not a skip.
      {"mate4_rook_cut", {{2, testing::kNotFound, 1}, {1, 2, 0}}},
      {"mated3", {{1, 1, 0}, {1, 1, 0}}},
  };
  return kPins;
}

// The extra depth of run 4. The table is filled again by runs 2 and 3 for every depth tried, since
// the search of the child changes it.
int child_extra(const MateCase& c, Evaluator e, SearchFeatures features, int table_extra) {
  for (int extra = 0; extra <= testing::kMaxExtraDepth; ++extra) {
    Position pos = parse(c.fen);
    TranspositionTable tt(16);
    for (int run = 0; run < 2; ++run) {
      run_search(pos, depth_for(depths(c)[0], table_extra), e, features, tt);
    }
    for (const char* text : c.child_line) {
      const std::optional<Move> move = pos.parse_uci(text);
      EXPECT_TRUE(move.has_value()) << text;
      if (!move.has_value()) return testing::kNotFound;
      pos.make(*move);
    }
    const int base = 2 * c.n - 3;
    if (run_search(pos, base + extra, e, features, tt).score == kMate - base) return extra;
  }
  return testing::kNotFound;
}

// Measures the extra depths of a case, compares them with its pin, and makes all four runs at the
// pinned depths.
void check_pinned_case(const MateCase& c, SearchFeatures features,
                       const std::map<std::string, Pin>& pins) {
  const auto found = pins.find(c.name);
  const Pin pin = found == pins.end() ? Pin{} : found->second;
  if (has_mate(c)) {
    Position pos = parse(c.fen);
    EXPECT_EQ(
        testing::extra_depths(c.name, pos, depths(c)[0], expected_score(c), features),
        (testing::ExtraDepths{pin.material.off, pin.material.table, pin.hce.off, pin.hce.table}));
  }
  if (!c.child_line.empty()) {
    const int material = child_extra(c, Evaluator::kMaterial, features, pin.material.table);
    const int hce = child_extra(c, Evaluator::kHce, features, pin.hce.table);
    std::cout << "extra depth of the child " << c.name << " base " << 2 * c.n - 3
              << " material/filled table " << material << " hce/filled table " << hce << '\n';
    EXPECT_EQ(material, pin.material.child);
    EXPECT_EQ(hce, pin.hce.child);
  }
  check_suite_case(c, features, pin.material, pin.hce);
}

class LmrSuite : public ::testing::TestWithParam<MateCase> {};

TEST_P(LmrSuite, FoundAtThePinnedDepth) {
  check_pinned_case(GetParam(), {.pvs = true, .null_move = true, .lmr = true, .aspiration = false},
                    lmr_pins());
}

INSTANTIATE_TEST_SUITE_P(Lmr, LmrSuite, ::testing::ValuesIn(cases()), case_name);

// The fourth suite: with aspiration windows. Alone they prune nothing, so every case must be found
// at the depths of the first suite. With null move pruning and late move reductions they change the
// bounds that decide where those two act, so the extra depths were measured again and have pins of
// their own, even where they equal those of the third suite (D-045).
const std::map<std::string, Pin>& everything_on_pins() {
  // The order is off, table, child.
  static const std::map<std::string, Pin> kPins = {
      {"mate3_quiet_rook", {{1, 1, 0}, {1, 1, 0}}},
      {"mate3_black", {{1, 1, 0}, {0, 0, 0}}},
      {"mate4_promotion", {{1, 1, 0}, {1, 0, 0}}},
      // Known limit, as without the windows: by material with a table, a mate in five ends the
      // search.
      {"mate4_rook_cut", {{2, testing::kNotFound, 1}, {1, 1, 0}}},
      {"mated3", {{1, 1, 0}, {1, 1, 0}}},
  };
  return kPins;
}

class AspirationSuite : public ::testing::TestWithParam<MateCase> {};

TEST_P(AspirationSuite, FoundAtTheUsualDepthWithoutPruning) {
  for (const bool pvs : {false, true}) {
    SCOPED_TRACE(pvs ? "PVS on" : "PVS off");
    check_suite_case(GetParam(),
                     {.pvs = pvs, .null_move = false, .lmr = false, .aspiration = true});
  }
}

TEST_P(AspirationSuite, FoundAtThePinnedDepthWithEverythingOn) {
  check_pinned_case(GetParam(), {.pvs = true, .null_move = true, .lmr = true, .aspiration = true},
                    everything_on_pins());
}

INSTANTIATE_TEST_SUITE_P(Aspiration, AspirationSuite, ::testing::ValuesIn(cases()), case_name);

// The prover needs a halfmove clock of 0; the child positions have the clock of their moves.
Position with_clock_zero(const Position& pos) {
  std::istringstream in(pos.fen());
  std::string board, side, castling, ep, halfmove, fullmove;
  in >> board >> side >> castling >> ep >> halfmove >> fullmove;
  return parse((board + " " + side + " " + castling + " " + ep + " 0 1").c_str());
}

std::vector<std::string> strings(const std::vector<const char*>& v) {
  std::vector<std::string> out(v.begin(), v.end());
  std::sort(out.begin(), out.end());
  return out;
}

bool stalemated(const Position& pos) {
  MoveList moves;
  pos.legal_moves(moves);
  return moves.empty() && !pos.in_check();
}

class Proof : public ::testing::TestWithParam<MateCase> {};

TEST_P(Proof, ProverAgrees) {
  const MateCase& c = GetParam();
  Position pos = parse(c.fen);
  testing::MateProver prover;
  switch (c.kind) {
    case Kind::kMate:
    case Kind::kTrap:
      EXPECT_EQ(prover.mate_distance(pos, c.n), c.n);
      EXPECT_EQ(prover.key_moves(pos, c.n), strings(c.best));
      break;
    case Kind::kMated:
      EXPECT_EQ(prover.mated_distance(pos, c.n), c.n);
      EXPECT_EQ(prover.longest_defences(pos, c.n), strings(c.best));
      break;
    case Kind::kStalemate:
      EXPECT_TRUE(stalemated(pos));
      break;
    case Kind::kOnlyMoveStalemates: {
      MoveList moves;
      pos.legal_moves(moves);
      ASSERT_EQ(moves.size(), 1);
      EXPECT_EQ(Position::to_uci(moves[0]), c.best[0]);
      pos.make(moves[0]);
      EXPECT_TRUE(stalemated(pos));
      break;
    }
  }
  if (c.kind == Kind::kTrap) {
    // Exactly the recorded moves stalemate, and no move mates at once.
    MoveList moves;
    pos.legal_moves(moves);
    std::vector<std::string> stalemating;
    for (const Move m : moves) {
      pos.make(m);
      if (stalemated(pos)) stalemating.push_back(Position::to_uci(m));
      pos.unmake();
    }
    std::sort(stalemating.begin(), stalemating.end());
    EXPECT_EQ(stalemating, strings(c.stalemating));
    EXPECT_FALSE(prover.mates_within(pos, 1));
  }
  if (!c.child_line.empty()) {
    Position child = pos;
    for (const char* text : c.child_line) {
      const std::optional<Move> move = child.parse_uci(text);
      ASSERT_TRUE(move.has_value()) << text;
      child.make(*move);
    }
    Position zero = with_clock_zero(child);
    EXPECT_EQ(prover.mate_distance(zero, c.n - 1), c.n - 1) << child.fen();
    // The recorded defence is one of the longest.
    Position after_key = pos;
    const std::optional<Move> key = after_key.parse_uci(c.child_line[0]);
    ASSERT_TRUE(key.has_value()) << c.child_line[0];
    after_key.make(*key);
    Position key_zero = with_clock_zero(after_key);
    const std::vector<std::string> longest = prover.longest_defences(key_zero, c.n - 1);
    EXPECT_TRUE(std::find(longest.begin(), longest.end(), c.child_line[1]) != longest.end());
  }
}

INSTANTIATE_TEST_SUITE_P(Proof, Proof, ::testing::ValuesIn(all_cases()), case_name);

}  // namespace
}  // namespace engine
