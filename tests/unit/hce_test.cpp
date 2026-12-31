// Handcrafted evaluation: the hashes of the tuned and the untuned tables, orientation, phase,
// taper, and symmetry between the colours (INV-S5). Expected scores were worked out by hand from
// the entries in src/eval/hce/pst_tables.hpp and untuned_tables.hpp, not taken from the engine.
#include "eval/hce/hce.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include "board/position.hpp"
#include "eval/material.hpp"
#include "support/colour_flip.hpp"
#include "support/random_games.hpp"

namespace engine {
namespace {

using testing::flip_fen;

constexpr std::array<PieceType, 6> kTypes = {PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
                                             PieceType::ROOK, PieceType::QUEEN,  PieceType::KING};

constexpr std::array<HceTables, 2> kBothTables = {HceTables::kTuned, HceTables::kUntuned};

const char* name_of(HceTables tables) {
  return tables == HceTables::kTuned ? "tuned" : "untuned";
}

Position parse(const char* fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? *pos : Position::startpos();
}

int evaluate(const char* fen, HceTables tables = HceTables::kTuned) {
  return evaluate_hce(parse(fen), tables);
}

// 64-bit FNV-1a over the 768 entries in decimal, each followed by a newline: midgame before
// endgame, then piece type, then square. The same as table_hash() in train/tuner/tables.py, so the
// value can be compared with the one in the tuner's report.
std::string table_hash(HceTables tables) {
  std::uint64_t hash = 0xCBF29CE484222325U;
  for (const bool midgame : {true, false}) {
    for (const PieceType type : kTypes) {
      for (int i = 0; i < 64; ++i) {
        const int entry = midgame ? pst_mg(type, Color::WHITE, Square(i), tables)
                                  : pst_eg(type, Color::WHITE, Square(i), tables);
        for (const char c : std::to_string(entry) + "\n") {
          // Through unsigned char: a negative char would set the upper 56 bits. All characters here
          // are ASCII, but the hash is defined on bytes.
          hash = (hash ^ static_cast<unsigned char>(c)) * 0x100000001B3U;
        }
      }
    }
  }
  std::ostringstream out;
  out << std::hex << std::setw(16) << std::setfill('0') << hash;
  return out.str();
}

// The tables that the tuner wrote and that the SPRT is about (docs/decisions.md D-048). Do not
// update this value to make the test pass: other tables are another evaluation, which needs a
// tuning run or a stated reason, an SPRT and a decisions entry of its own.
TEST(HceTables, TunedValuesAreFrozen) {
  EXPECT_EQ(table_hash(HceTables::kTuned), "71f957bcb0f7d8e6");
}

// The tables from before the tuning, the other side of the same match. The tuner printed this hash
// for the tables it started from.
TEST(HceTables, UntunedValuesAreFrozen) {
  EXPECT_EQ(table_hash(HceTables::kUntuned), "cdd38d9a3db27265");
}

// The literal scores below are for given squares, so tables read upside down for both colours fail
// them. This test adds the relation between the colours.
TEST(HceTables, BlackReadsTheRanksMirrored) {
  for (const HceTables tables : kBothTables) {
    for (const PieceType type : kTypes) {
      for (int i = 0; i < 64; ++i) {
        SCOPED_TRACE(std::string(name_of(tables)) + " " + std::string(type) + " index " +
                     std::to_string(i));
        EXPECT_EQ(pst_mg(type, Color::BLACK, Square(i), tables),
                  pst_mg(type, Color::WHITE, Square(i ^ 56), tables));
        EXPECT_EQ(pst_eg(type, Color::BLACK, Square(i), tables),
                  pst_eg(type, Color::WHITE, Square(i ^ 56), tables));
      }
    }
  }
}

TEST(Hce, Literals) {
  // Kings only, so phase 0 and only the endgame tables count. Kings have no material value. The
  // king on its own e1 square is worth -94 for both sides, so the first pair cancels.
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), 0);
  // e4 is -25: -25 + 94.
  EXPECT_EQ(evaluate("4k3/8/8/8/4K3/8/8/8 w - - 0 1"), 69);
  EXPECT_EQ(evaluate("4k3/8/8/8/4K3/8/8/8 b - - 0 1"), -69);
  // a1 is -35: -35 + 94.
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/K7 w - - 0 1"), 59);
  // Pawns add no phase: 100 plus the endgame entry, 37 on e3, 69 on e6 and 9 on e4.
  EXPECT_EQ(evaluate("4k3/8/8/8/8/4P3/8/4K3 w - - 0 1"), 137);
  EXPECT_EQ(evaluate("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1"), 169);
  EXPECT_EQ(evaluate("4k3/8/8/4p3/8/8/8/4K3 b - - 0 1"), 109);
  EXPECT_EQ(evaluate("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1"), 109);
}

// Phase 24, so the table part is the midgame sum alone.
TEST(Hce, OpeningMoves) {
  Position pos = Position::startpos();
  EXPECT_EQ(evaluate_hce(pos), 0);
  // The pawn goes from -81 on e2 to -39 on e4, seen by Black.
  pos.make(*pos.parse_uci("e2e4"));
  EXPECT_EQ(evaluate_hce(pos), -42);
  // The knight goes from -67 on g1 to -37 on f3.
  pos = Position::startpos();
  pos.make(*pos.parse_uci("g1f3"));
  EXPECT_EQ(evaluate_hce(pos), -30);
}

// The same positions with the tables from before the tuning, worked out from their formulas. They
// show that kUntuned reaches the evaluation; the hash above covers every entry.
TEST(Hce, UntunedLiterals) {
  constexpr HceTables kOld = HceTables::kUntuned;
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/4K3 w - - 0 1", kOld), 0);
  EXPECT_EQ(evaluate("4k3/8/8/8/4K3/8/8/8 w - - 0 1", kOld), 30);
  EXPECT_EQ(evaluate("4k3/8/8/8/4K3/8/8/8 b - - 0 1", kOld), -30);
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/K7 w - - 0 1", kOld), -30);
  EXPECT_EQ(evaluate("4k3/8/8/8/8/4P3/8/4K3 w - - 0 1", kOld), 104);
  EXPECT_EQ(evaluate("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1", kOld), 164);
  EXPECT_EQ(evaluate("4k3/8/8/4p3/8/8/8/4K3 b - - 0 1", kOld), 116);
  EXPECT_EQ(evaluate("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1", kOld), 116);
  Position pos = Position::startpos();
  pos.make(*pos.parse_uci("e2e4"));
  EXPECT_EQ(evaluate_hce(pos, kOld), -18);
  pos = Position::startpos();
  pos.make(*pos.parse_uci("g1f3"));
  EXPECT_EQ(evaluate_hce(pos, kOld), -25);
}

TEST(Hce, Phase) {
  EXPECT_EQ(game_phase(Position::startpos()), kMaxPhase);
  EXPECT_EQ(kMaxPhase, 24);
  EXPECT_EQ(game_phase(parse("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1")), 0);
  // One of each: 1 + 1 + 2 + 4.
  EXPECT_EQ(game_phase(parse("4k3/8/8/8/8/8/8/NBRQK3 w - - 0 1")), 8);
  EXPECT_EQ(game_phase(parse("nbrqk3/8/8/8/8/8/8/4K3 w - - 0 1")), 8);
  // Three extra queens give 36 before the cap.
  EXPECT_EQ(game_phase(parse("rnbqkbnr/pppppppp/8/8/8/8/QQQPPPPP/RNBQKBNR w KQkq - 0 1")), 24);
}

struct Sums {
  int mg = 0;
  int eg = 0;
  int phase = 0;
};

// From the side to move, computed from the accessors and the board, independently of hce.cpp.
Sums table_sums(const Position& pos, HceTables tables = HceTables::kTuned) {
  Sums sums;
  const Color us = pos.side_to_move();
  for (int i = 0; i < 64; ++i) {
    const Piece piece = pos.piece_at(Square(i));
    if (piece == Piece::NONE) continue;
    const PieceType type = piece.type();
    const int sign = piece.color() == us ? 1 : -1;
    sums.mg += sign * pst_mg(type, piece.color(), Square(i), tables);
    sums.eg += sign * pst_eg(type, piece.color(), Square(i), tables);
    if (type == PieceType::KNIGHT || type == PieceType::BISHOP) sums.phase += 1;
    if (type == PieceType::ROOK) sums.phase += 2;
    if (type == PieceType::QUEEN) sums.phase += 4;
  }
  sums.phase = std::min(sums.phase, 24);
  return sums;
}

TEST(Hce, TaperEndpoints) {
  for (const HceTables tables : kBothTables) {
    SCOPED_TRACE(name_of(tables));
    // Phase 24: the midgame sum.
    const Position full = parse("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    const Sums at_full = table_sums(full, tables);
    ASSERT_EQ(at_full.phase, 24);
    EXPECT_NE(at_full.mg, at_full.eg);
    EXPECT_EQ(evaluate_hce(full, tables) - evaluate_material(full), at_full.mg);
    // Phase 0: the endgame sum.
    const Position bare = parse("4k3/pppp1ppp/8/8/4P3/8/PPPP1PPP/4K3 b - - 0 1");
    const Sums at_bare = table_sums(bare, tables);
    ASSERT_EQ(at_bare.phase, 0);
    EXPECT_NE(at_bare.mg, at_bare.eg);
    EXPECT_EQ(evaluate_hce(bare, tables) - evaluate_material(bare), at_bare.eg);
  }
}

// Material sits outside the taper, so the difference is exactly the tapered table part.
TEST(Hce, IsMaterialPlusTheTaperedTables) {
  int positions = 0;
  testing::for_each_random_game(4, [&](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [&](Position& p) {
      for (const HceTables tables : kBothTables) {
        const Sums s = table_sums(p, tables);
        EXPECT_EQ(game_phase(p), s.phase) << p.fen();
        EXPECT_EQ(evaluate_hce(p, tables) - evaluate_material(p),
                  (s.mg * s.phase + s.eg * (24 - s.phase)) / 24)
            << name_of(tables) << " " << p.fen();
      }
      ++positions;
    });
  });
  EXPECT_GT(positions, 1000);
}

// The tuner in train/tuner has its own copy of this evaluation, in Python, and fits the tables with
// it. Both must give the scores in tests/data/hce_fixture.txt, one "<fen>;<score>" per line with
// the score from the side to move; train/tests/test_tuner_eval.py reads the same file. The scores
// were computed from the entries in pst_tables.hpp by slow_evaluation() in
// train/tests/tuner_samples.py, not printed by the engine.
TEST(Hce, MatchesTheSharedFixture) {
  std::ifstream in(NNUE_TEST_DATA_DIR "/hce_fixture.txt");
  ASSERT_TRUE(in.good()) << "cannot open hce_fixture.txt";
  std::string line;
  int white_to_move = 0, black_to_move = 0;
  int bare = 0, full = 0, tapered = 0, over_the_cap = 0;
  int cut_from_below = 0, cut_from_above = 0;
  while (std::getline(in, line)) {
    SCOPED_TRACE(line);
    const std::size_t separator = line.find(';');
    ASSERT_NE(separator, std::string::npos);
    const std::string fen = line.substr(0, separator);
    const std::optional<Position> pos = Position::from_fen(fen);
    ASSERT_TRUE(pos.has_value());
    EXPECT_EQ(pos->fen(), fen);
    EXPECT_EQ(evaluate_hce(*pos), std::stoi(line.substr(separator + 1)));

    ++(pos->side_to_move() == Color::WHITE ? white_to_move : black_to_move);
    const Sums s = table_sums(*pos);
    ++(s.phase == 0 ? bare : s.phase == 24 ? full : tapered);
    int uncapped = 0;
    for (int i = 0; i < 64; ++i) {
      const Piece piece = pos->piece_at(Square(i));
      if (piece == Piece::NONE) continue;
      const PieceType type = piece.type();
      if (type == PieceType::KNIGHT || type == PieceType::BISHOP) uncapped += 1;
      if (type == PieceType::ROOK) uncapped += 2;
      if (type == PieceType::QUEEN) uncapped += 4;
    }
    if (uncapped > 24) ++over_the_cap;
    const int remainder = (s.mg * s.phase + s.eg * (24 - s.phase)) % 24;
    if (remainder < 0) ++cut_from_below;
    if (remainder > 0) ++cut_from_above;
  }
  // Guards the fixture against edits that drop a case the two implementations could differ on.
  EXPECT_GE(white_to_move, 5);
  EXPECT_GE(black_to_move, 5);
  EXPECT_GE(bare, 3);
  EXPECT_GE(full, 3);
  EXPECT_GE(tapered, 5);
  EXPECT_GE(over_the_cap, 2);
  EXPECT_GE(cut_from_below, 3);
  EXPECT_GE(cut_from_above, 3);
}

// Written by hand, as in material_test.cpp. Only equality within each pair is asserted here;
// literal scores are in Hce.Literals and Hce.OpeningMoves.
TEST(Hce, SameScoreForHandFlippedPairs) {
  constexpr std::pair<const char*, const char*> kPairs[] = {
      {"4k3/8/8/4p3/8/8/8/4K3 b - - 0 1", "4k3/8/8/8/4P3/8/8/4K3 w - - 0 1"},
      {"4k3/8/2n5/4p3/8/8/8/4K3 b - - 0 1", "4k3/8/8/8/4P3/2N5/8/4K3 w - - 0 1"},
      {"r3k3/1p6/8/8/8/8/8/2B1K3 w - - 0 1", "2b1k3/8/8/8/8/8/1P6/R3K3 b - - 0 1"},
      {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
       "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
      {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "8/4p1p1/8/1r3P1K/kp5R/3P4/2P5/8 b - - 0 1"},
  };
  for (const auto& [fen, flipped] : kPairs) {
    SCOPED_TRACE(fen);
    EXPECT_EQ(flip_fen(fen), flipped);
    for (const HceTables tables : kBothTables) {
      EXPECT_EQ(evaluate(fen, tables), evaluate(flipped, tables)) << name_of(tables);
    }
  }
}

// INV-S5 at the unit level, along random games.
TEST(Hce, SameScoreForTheFlippedPosition) {
  int positions = 0;
  testing::for_each_random_game(4, [&](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [&](Position& p) {
      const std::string fen = p.fen();
      const std::optional<Position> flipped = Position::from_fen(flip_fen(fen));
      ASSERT_TRUE(flipped.has_value()) << flip_fen(fen);
      for (const HceTables tables : kBothTables) {
        EXPECT_EQ(evaluate_hce(p, tables), evaluate_hce(*flipped, tables))
            << name_of(tables) << " " << fen;
      }
      ++positions;
    });
  });
  EXPECT_GT(positions, 1000);
}

// The same board with the other side to move, without an en passant square. Not legal, and so
// nullopt, if the side that was to move is in check.
std::optional<Position> other_side_to_move(const std::string& fen) {
  std::istringstream in(fen);
  std::string board, side, castling, ep, halfmove, fullmove;
  in >> board >> side >> castling >> ep >> halfmove >> fullmove;
  return Position::from_fen(board + " " + (side == "w" ? "b" : "w") + " " + castling + " - " +
                            halfmove + " " + fullmove);
}

// mg, eg and material negate and the phase stays, so the score negates exactly because the taper
// truncates toward zero. The colour flip above keeps both sums and cannot see the rounding; this
// test can, whenever the tapered sum is not a multiple of 24. Holds only while the HCE has no
// side-to-move (tempo) term.
TEST(Hce, TheOtherSideToMoveGetsTheNegatedScore) {
  int positions = 0;
  std::array<int, 2> not_multiples = {};
  testing::for_each_random_game(4, [&](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [&](Position& p) {
      if (p.in_check()) return;
      const std::optional<Position> other = other_side_to_move(p.fen());
      ASSERT_TRUE(other.has_value()) << p.fen();
      for (std::size_t i = 0; i < kBothTables.size(); ++i) {
        const HceTables tables = kBothTables[i];
        EXPECT_EQ(evaluate_hce(*other, tables), -evaluate_hce(p, tables))
            << name_of(tables) << " " << p.fen();
        const Sums s = table_sums(p, tables);
        if ((s.mg * s.phase + s.eg * (24 - s.phase)) % 24 != 0) ++not_multiples[i];
      }
      ++positions;
    });
  });
  EXPECT_GT(positions, 1000);
  for (const int count : not_multiples) EXPECT_GT(count, 100);
}

}  // namespace
}  // namespace engine
