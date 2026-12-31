// Handcrafted evaluation: the tables against their stated formulas and rules, orientation, phase,
// taper, and symmetry between the colours (INV-S5). Expected values were worked out by hand from
// the formulas in src/eval/hce/pst_tables.hpp, not taken from the engine.
#include "eval/hce/hce.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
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

int mg(PieceType type, const char* square) {
  return pst_mg(type, Color::WHITE, Square(std::string_view(square)));
}
int eg(PieceType type, const char* square) {
  return pst_eg(type, Color::WHITE, Square(std::string_view(square)));
}

Position parse(const char* fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? *pos : Position::startpos();
}

int evaluate(const char* fen) {
  return evaluate_hce(parse(fen));
}

// A second implementation of the formulas, written from the header comment of pst_tables.hpp. It
// shares no code with the tables, so an entry pasted or edited wrongly makes the two disagree.
int formula(PieceType type, bool midgame, int index) {
  const int f = index % 8;
  const int r = index / 8;
  const int df = f <= 3 ? 3 - f : f - 4;
  const int dr = r <= 3 ? 3 - r : r - 4;
  const int man = df + dr;
  const int cheb = std::max(df, dr);
  const int rim = (df == 3 || dr == 3) ? 1 : 0;
  const int mob = 13 - 2 * cheb;
  if (type == PieceType::PAWN) {
    if (r == 0 || r == 7) return 0;
    const int advance = (r - 1) * (r - 1);
    if (!midgame) return 4 * advance;
    return 2 * advance + ((r == 3 || r == 4) ? 5 * std::max(0, 2 - df) : 0);
  }
  if (type == PieceType::KNIGHT) return midgame ? 15 - 5 * man - 10 * rim : 10 - 4 * man - 5 * rim;
  if (type == PieceType::BISHOP) return midgame ? 3 * (mob - 7) - (r == 0 ? 10 : 0) : 2 * (mob - 7);
  if (type == PieceType::ROOK) {
    const int seventh = r == 6 ? 1 : 0;
    return midgame ? 20 * seventh + (df == 0 ? 5 : 0) : 10 * seventh;
  }
  if (type == PieceType::QUEEN) return midgame ? 2 * (3 - cheb) : 5 * (3 - cheb);
  constexpr std::array<int, 4> kShelter = {-10, 0, 20, 10};
  return midgame ? kShelter[static_cast<std::size_t>(df)] - 20 * std::min(r, 3) : 30 - 10 * man;
}

TEST(HceTables, MatchTheStatedFormulas) {
  int checked = 0;
  for (const PieceType type : kTypes) {
    for (int i = 0; i < 64; ++i) {
      SCOPED_TRACE(std::string(type) + " index " + std::to_string(i));
      EXPECT_EQ(pst_mg(type, Color::WHITE, Square(i)), formula(type, true, i));
      EXPECT_EQ(pst_eg(type, Color::WHITE, Square(i)), formula(type, false, i));
      checked += 2;
    }
  }
  EXPECT_EQ(checked, 768);
}

TEST(HceTables, PawnsGainValueAsTheyAdvance) {
  for (char file = 'a'; file <= 'h'; ++file) {
    for (char rank = '2'; rank < '7'; ++rank) {
      const std::string here{file, rank};
      const std::string next{file, static_cast<char>(rank + 1)};
      SCOPED_TRACE(here);
      EXPECT_LT(mg(PieceType::PAWN, here.c_str()), mg(PieceType::PAWN, next.c_str()));
      EXPECT_LT(eg(PieceType::PAWN, here.c_str()), eg(PieceType::PAWN, next.c_str()));
    }
  }
  // Values by rank from 2 to 7, worked out by hand.
  constexpr std::array<int, 6> kEndgame = {0, 4, 16, 36, 64, 100};
  constexpr std::array<int, 6> kMidgameE = {0, 2, 18, 28, 32, 50};
  constexpr std::array<int, 6> kMidgameA = {0, 2, 8, 18, 32, 50};
  for (int i = 0; i < 6; ++i) {
    const char rank = static_cast<char>('2' + i);
    const std::string e{'e', rank};
    const std::string a{'a', rank};
    EXPECT_EQ(eg(PieceType::PAWN, e.c_str()), kEndgame[static_cast<std::size_t>(i)]) << e;
    EXPECT_EQ(mg(PieceType::PAWN, e.c_str()), kMidgameE[static_cast<std::size_t>(i)]) << e;
    EXPECT_EQ(mg(PieceType::PAWN, a.c_str()), kMidgameA[static_cast<std::size_t>(i)]) << a;
  }
  EXPECT_GT(mg(PieceType::PAWN, "e4"), mg(PieceType::PAWN, "a4"));
  EXPECT_GT(mg(PieceType::PAWN, "d5"), mg(PieceType::PAWN, "h5"));
  EXPECT_EQ(eg(PieceType::PAWN, "e4"), eg(PieceType::PAWN, "a4"));
}

bool on_rim(int index) {
  const int f = index % 8;
  const int r = index / 8;
  return f == 0 || f == 7 || r == 0 || r == 7;
}

TEST(HceTables, KnightsBelongInTheCentre) {
  EXPECT_EQ(mg(PieceType::KNIGHT, "d4"), 15);
  EXPECT_EQ(mg(PieceType::KNIGHT, "c3"), 5);
  EXPECT_EQ(mg(PieceType::KNIGHT, "f3"), 5);
  EXPECT_EQ(mg(PieceType::KNIGHT, "a4"), -10);
  EXPECT_EQ(mg(PieceType::KNIGHT, "b1"), -20);
  EXPECT_EQ(mg(PieceType::KNIGHT, "g1"), -20);
  EXPECT_EQ(mg(PieceType::KNIGHT, "a1"), -25);
  for (const auto table : {pst_mg, pst_eg}) {
    const auto at = [table](const char* sq) {
      return table(PieceType::KNIGHT, Color::WHITE, Square(std::string_view(sq)));
    };
    EXPECT_GT(at("d4"), at("c3"));
    EXPECT_GT(at("c3"), at("a4"));
    EXPECT_GT(at("a4"), at("a1"));
    // Every rim square below every other square.
    for (int rim = 0; rim < 64; ++rim) {
      if (!on_rim(rim)) continue;
      for (int inner = 0; inner < 64; ++inner) {
        if (on_rim(inner)) continue;
        EXPECT_LT(table(PieceType::KNIGHT, Color::WHITE, Square(rim)),
                  table(PieceType::KNIGHT, Color::WHITE, Square(inner)))
            << rim << " " << inner;
      }
    }
  }
}

TEST(HceTables, BishopsPreferLongDiagonals) {
  EXPECT_EQ(mg(PieceType::BISHOP, "d4"), 18);
  EXPECT_EQ(mg(PieceType::BISHOP, "c3"), 12);
  EXPECT_EQ(mg(PieceType::BISHOP, "b2"), 6);
  EXPECT_EQ(mg(PieceType::BISHOP, "c2"), 6);
  EXPECT_EQ(mg(PieceType::BISHOP, "c1"), -10);
  EXPECT_EQ(mg(PieceType::BISHOP, "a1"), -10);
  for (const auto table : {pst_mg, pst_eg}) {
    const auto at = [table](const char* sq) {
      return table(PieceType::BISHOP, Color::WHITE, Square(std::string_view(sq)));
    };
    EXPECT_GT(at("d4"), at("c3"));
    EXPECT_GT(at("c3"), at("b2"));
  }
  EXPECT_GT(eg(PieceType::BISHOP, "b2"), eg(PieceType::BISHOP, "a1"));
  // Undeveloped in the midgame only.
  EXPECT_LT(mg(PieceType::BISHOP, "c1"), mg(PieceType::BISHOP, "c2"));
}

TEST(HceTables, RooksPreferTheSeventhRank) {
  EXPECT_EQ(mg(PieceType::ROOK, "a1"), 0);
  EXPECT_EQ(mg(PieceType::ROOK, "d1"), 5);
  EXPECT_EQ(mg(PieceType::ROOK, "a7"), 20);
  EXPECT_EQ(mg(PieceType::ROOK, "d7"), 25);
  EXPECT_GT(mg(PieceType::ROOK, "a7"), mg(PieceType::ROOK, "a6"));
  EXPECT_GT(eg(PieceType::ROOK, "a7"), eg(PieceType::ROOK, "a6"));
  EXPECT_GT(mg(PieceType::ROOK, "d1"), mg(PieceType::ROOK, "a1"));
  EXPECT_EQ(eg(PieceType::ROOK, "d1"), eg(PieceType::ROOK, "a1"));
}

TEST(HceTables, QueensCentraliseMoreInTheEndgame) {
  EXPECT_EQ(eg(PieceType::QUEEN, "d4"), 15);
  EXPECT_EQ(eg(PieceType::QUEEN, "a1"), 0);
  EXPECT_EQ(mg(PieceType::QUEEN, "d4") - mg(PieceType::QUEEN, "a1"), 6);
  EXPECT_EQ(eg(PieceType::QUEEN, "d4") - eg(PieceType::QUEEN, "a1"), 15);
}

TEST(HceTables, KingsShelterThenCentralise) {
  EXPECT_EQ(mg(PieceType::KING, "g1"), 20);
  EXPECT_EQ(mg(PieceType::KING, "b1"), 20);
  EXPECT_EQ(mg(PieceType::KING, "h1"), 10);
  EXPECT_EQ(mg(PieceType::KING, "f1"), 0);
  EXPECT_EQ(mg(PieceType::KING, "e1"), -10);
  EXPECT_EQ(mg(PieceType::KING, "e2"), -30);
  EXPECT_EQ(mg(PieceType::KING, "e4"), -70);
  EXPECT_EQ(eg(PieceType::KING, "e4"), 30);
  EXPECT_EQ(eg(PieceType::KING, "d5"), 30);
  EXPECT_EQ(eg(PieceType::KING, "e1"), 0);
  EXPECT_EQ(eg(PieceType::KING, "a1"), -30);
}

// A deliberate simplification of the rules: the queenside and the kingside are treated alike.
TEST(HceTables, AreSymmetricBetweenTheWings) {
  for (const PieceType type : kTypes) {
    for (int i = 0; i < 64; ++i) {
      const int mirrored = i ^ 7;  // file f becomes 7 - f, the rank stays
      SCOPED_TRACE(std::string(type) + " index " + std::to_string(i));
      EXPECT_EQ(pst_mg(type, Color::WHITE, Square(i)),
                pst_mg(type, Color::WHITE, Square(mirrored)));
      EXPECT_EQ(pst_eg(type, Color::WHITE, Square(i)),
                pst_eg(type, Color::WHITE, Square(mirrored)));
    }
  }
}

// The rank-dependent rules above are asserted for White on a1-based squares, so tables read upside
// down for both colours fail them. This test adds the relation between the colours.
TEST(HceTables, BlackReadsTheRanksMirrored) {
  for (const PieceType type : kTypes) {
    for (int i = 0; i < 64; ++i) {
      SCOPED_TRACE(std::string(type) + " index " + std::to_string(i));
      EXPECT_EQ(pst_mg(type, Color::BLACK, Square(i)), pst_mg(type, Color::WHITE, Square(i ^ 56)));
      EXPECT_EQ(pst_eg(type, Color::BLACK, Square(i)), pst_eg(type, Color::WHITE, Square(i ^ 56)));
    }
  }
}

TEST(Hce, Literals) {
  // Kings only, so phase 0 and only the endgame tables count. Kings have no material value.
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), 0);
  EXPECT_EQ(evaluate("4k3/8/8/8/4K3/8/8/8 w - - 0 1"), 30);
  EXPECT_EQ(evaluate("4k3/8/8/8/4K3/8/8/8 b - - 0 1"), -30);
  EXPECT_EQ(evaluate("4k3/8/8/8/8/8/8/K7 w - - 0 1"), -30);
  // Pawns add no phase: 100 plus the endgame entry.
  EXPECT_EQ(evaluate("4k3/8/8/8/8/4P3/8/4K3 w - - 0 1"), 104);
  EXPECT_EQ(evaluate("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1"), 164);
  EXPECT_EQ(evaluate("4k3/8/8/4p3/8/8/8/4K3 b - - 0 1"), 116);
  EXPECT_EQ(evaluate("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1"), 116);
}

// Phase 24, so the table part is the midgame sum alone.
TEST(Hce, OpeningMoves) {
  Position pos = Position::startpos();
  EXPECT_EQ(evaluate_hce(pos), 0);
  pos.make(*pos.parse_uci("e2e4"));
  EXPECT_EQ(evaluate_hce(pos), -18);
  pos = Position::startpos();
  pos.make(*pos.parse_uci("g1f3"));
  EXPECT_EQ(evaluate_hce(pos), -25);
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
Sums table_sums(const Position& pos) {
  Sums sums;
  const Color us = pos.side_to_move();
  for (int i = 0; i < 64; ++i) {
    const Piece piece = pos.piece_at(Square(i));
    if (piece == Piece::NONE) continue;
    const PieceType type = piece.type();
    const int sign = piece.color() == us ? 1 : -1;
    sums.mg += sign * pst_mg(type, piece.color(), Square(i));
    sums.eg += sign * pst_eg(type, piece.color(), Square(i));
    if (type == PieceType::KNIGHT || type == PieceType::BISHOP) sums.phase += 1;
    if (type == PieceType::ROOK) sums.phase += 2;
    if (type == PieceType::QUEEN) sums.phase += 4;
  }
  sums.phase = std::min(sums.phase, 24);
  return sums;
}

TEST(Hce, TaperEndpoints) {
  // Phase 24: the midgame sum.
  const Position full = parse("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const Sums at_full = table_sums(full);
  ASSERT_EQ(at_full.phase, 24);
  EXPECT_NE(at_full.mg, at_full.eg);
  EXPECT_EQ(evaluate_hce(full) - evaluate_material(full), at_full.mg);
  // Phase 0: the endgame sum.
  const Position bare = parse("4k3/pppp1ppp/8/8/4P3/8/PPPP1PPP/4K3 b - - 0 1");
  const Sums at_bare = table_sums(bare);
  ASSERT_EQ(at_bare.phase, 0);
  EXPECT_NE(at_bare.mg, at_bare.eg);
  EXPECT_EQ(evaluate_hce(bare) - evaluate_material(bare), at_bare.eg);
}

// Material sits outside the taper, so the difference is exactly the tapered table part.
TEST(Hce, IsMaterialPlusTheTaperedTables) {
  int positions = 0;
  testing::for_each_random_game(4, [&](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [&](Position& p) {
      const Sums s = table_sums(p);
      EXPECT_EQ(game_phase(p), s.phase) << p.fen();
      EXPECT_EQ(evaluate_hce(p) - evaluate_material(p),
                (s.mg * s.phase + s.eg * (24 - s.phase)) / 24)
          << p.fen();
      ++positions;
    });
  });
  EXPECT_GT(positions, 1000);
}

// The tuner in train/tuner has its own copy of this evaluation, in Python, and fits the tables with
// it. Both must give the scores in tests/data/hce_fixture.txt, one "<fen>;<score>" per line with
// the score from the side to move; train/tests/test_tuner_eval.py reads the same file. The scores
// were computed from the formulas in pst_tables.hpp by a separate script, not printed by the
// engine.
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
    EXPECT_EQ(evaluate(fen), evaluate(flipped));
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
      EXPECT_EQ(evaluate_hce(p), evaluate_hce(*flipped)) << fen;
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
  int not_multiples = 0;
  testing::for_each_random_game(4, [&](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [&](Position& p) {
      if (p.in_check()) return;
      const std::optional<Position> other = other_side_to_move(p.fen());
      ASSERT_TRUE(other.has_value()) << p.fen();
      EXPECT_EQ(evaluate_hce(*other), -evaluate_hce(p)) << p.fen();
      const Sums s = table_sums(p);
      if ((s.mg * s.phase + s.eg * (24 - s.phase)) % 24 != 0) ++not_multiples;
      ++positions;
    });
  });
  EXPECT_GT(positions, 1000);
  EXPECT_GT(not_multiples, 100);
}

}  // namespace
}  // namespace engine
