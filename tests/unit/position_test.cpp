// FEN validation, UCI move text, pre-move facts, tactical moves and draw queries of Position.
#include "board/position.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "support/random_games.hpp"

namespace engine {
namespace {

// Accepted FENs.

struct AcceptedFen {
  const char* why;
  const char* fen;
  const char* normalised;
};

constexpr AcceptedFen kAccepted[] = {
    {"four fields", "4k3/8/8/8/8/8/8/4K3 w - -", "4k3/8/8/8/8/8/8/4K3 w - - 0 1"},
    {"six fields", "4k3/8/8/8/8/8/8/4K3 b - - 12 34", "4k3/8/8/8/8/8/8/4K3 b - - 12 34"},
    {"fullmove 0 becomes 1", "4k3/8/8/8/8/8/8/4K3 w - - 0 0", "4k3/8/8/8/8/8/8/4K3 w - - 0 1"},
    {"halfmove limit", "4k3/8/8/8/8/8/8/4K3 w - - 150 90", "4k3/8/8/8/8/8/8/4K3 w - - 150 90"},
    {"fullmove limit", "4k3/8/8/8/8/8/8/4K3 b - - 0 9999", "4k3/8/8/8/8/8/8/4K3 b - - 0 9999"},
    {"some castling rights", "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1",
     "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1"},
    {"castling rights in another order", "r3k2r/8/8/8/8/8/8/R3K2R w qkQK - 0 1",
     "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"},
    {"eight promoted knights", "4k3/8/8/8/8/8/NNN5/NNNNKNNN w - - 0 1",
     "4k3/8/8/8/8/8/NNN5/NNNNKNNN w - - 0 1"},
    {"side to move in check", "4k3/8/8/8/8/8/8/K3R3 b - - 0 1", "4k3/8/8/8/8/8/8/K3R3 b - - 0 1"},
    // Reached by a pawn capturing from f7 onto e8, which opens the seventh rank.
    {"double check by two rook lines", "4Q3/4k2R/8/8/8/8/8/4K3 b - - 0 1",
     "4Q3/4k2R/8/8/8/8/8/4K3 b - - 0 1"},
    {"double check by knight and rook", "4k3/8/3N4/8/8/8/8/K3R3 b - - 0 1",
     "4k3/8/3N4/8/8/8/8/K3R3 b - - 0 1"},
    // Reached by e5xd6 en passant, which opens the e-file and the diagonal from c6.
    {"double check by en passant", "4R3/8/2BP4/8/4k3/8/8/4K3 b - - 0 1",
     "4R3/8/2BP4/8/4k3/8/8/4K3 b - - 0 1"},
    {"capturable en passant, white", "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1",
     "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1"},
    {"capturable en passant, black", "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
     "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1"},
    // The push itself gives check, directly or by opening a line. Both are legal double pushes.
    {"en passant captures the checking pawn", "4k3/8/8/3Pp3/5K2/8/8/8 w - e6 0 1",
     "4k3/8/8/3Pp3/5K2/8/8/8 w - e6 0 1"},
    {"push opened a check that en passant cannot meet", "3bk3/8/8/3Pp3/7K/8/8/8 w - e6 0 1",
     "3bk3/8/8/3Pp3/7K/8/8/8 w - - 0 1"},
    {"en passant without a capturing pawn is dropped", "4k3/8/8/4p3/8/8/8/4K3 w - e6 0 1",
     "4k3/8/8/4p3/8/8/8/4K3 w - - 0 1"},
    {"en passant by a pinned pawn is dropped", "3k4/8/8/8/3pP3/8/8/3RK3 b - e3 0 1",
     "3k4/8/8/8/3pP3/8/8/3RK3 b - - 0 1"},
};

TEST(PositionFen, AcceptsAndNormalises) {
  for (const AcceptedFen& c : kAccepted) {
    SCOPED_TRACE(std::string(c.why) + ": " + c.fen);
    const auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    EXPECT_EQ(pos->fen(), c.normalised);
  }
}

// Rejected FENs. Each breaks one rule only, so removing that rule makes the test fail.

struct RejectedFen {
  const char* why;
  const char* fen;
};

constexpr RejectedFen kRejected[] = {
    // Number of fields.
    {"empty", ""},
    {"only spaces", "   "},
    {"three fields", "4k3/8/8/8/8/8/8/4K3 w -"},
    {"five fields", "4k3/8/8/8/8/8/8/4K3 w - - 0"},
    {"seven fields", "4k3/8/8/8/8/8/8/4K3 w - - 0 1 x"},
    {"double space", "4k3/8/8/8/8/8/8/4K3  w - - 0 1"},
    {"empty castling field, four fields", "4k3/8/8/8/8/8/8/4K3 w  -"},
    {"empty castling field, six fields", "4k3/8/8/8/8/8/8/4K3 w  - 0 1"},
    {"leading space", " 4k3/8/8/8/8/8/8/4K3 w - - 0 1"},
    {"trailing space", "4k3/8/8/8/8/8/8/4K3 w - - 0 1 "},
    // Text the library cannot parse.
    {"last rank too short", "4k3/8/8/8/8/8/8/4K2 w - - 0 1"},
    {"rank too long", "4k3/8/8/8/8/8/8/4K4 w - - 0 1"},
    {"seven ranks", "4k3/8/8/8/8/8/4K3 w - - 0 1"},
    {"unknown piece", "4k3/8/8/8/8/8/8/4K2X w - - 0 1"},
    {"unknown side", "4k3/8/8/8/8/8/8/4K3 x - - 0 1"},
    {"en passant is not a square", "4k3/8/8/8/8/8/8/4K3 w - e9 0 1"},
    // One king each.
    {"no white king", "4k3/8/8/8/8/8/8/8 w - - 0 1"},
    {"no black king", "8/8/8/8/8/8/8/4K3 w - - 0 1"},
    {"two white kings", "4k3/8/8/8/8/8/8/K3K3 w - - 0 1"},
    {"two black kings", "k3k3/8/8/8/8/8/8/4K3 w - - 0 1"},
    // Pawns on the first or last rank.
    {"white pawn on rank 1", "4k3/8/8/8/8/8/8/P3K3 w - - 0 1"},
    {"white pawn on rank 8", "P3k3/8/8/8/8/8/8/4K3 w - - 0 1"},
    {"black pawn on rank 1", "4k3/8/8/8/8/8/8/p3K3 w - - 0 1"},
    {"black pawn on rank 8", "p3k3/8/8/8/8/8/8/4K3 w - - 0 1"},
    // Material that no game can reach.
    {"17 white pieces", "rnbqkbnr/pppppppp/8/8/8/N7/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
    {"17 black pieces", "rnbqkbnr/pppppppp/n7/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
    {"nine white pawns", "4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1"},
    {"nine black pawns", "4k3/pppppppp/p7/8/8/8/8/4K3 w - - 0 1"},
    {"nine promoted knights", "4k3/8/8/8/8/8/NNNN4/NNNNKNNN w - - 0 1"},
    {"eight promoted knights and a pawn", "4k3/8/8/8/8/P7/NNN5/NNNNKNNN w - - 0 1"},
    {"third rook with all pawns", "4k3/8/8/8/8/R7/PPPPPPPP/R3K2R w - - 0 1"},
    {"second queen with all pawns", "4k3/8/8/8/8/Q7/PPPPPPPP/3QK3 w - - 0 1"},
    {"third bishop with all pawns", "4k3/8/8/8/8/B7/PPPPPPPP/2B1KB2 w - - 0 1"},
    // The side that just moved cannot have left its king in check.
    {"black king capturable", "4k3/8/8/8/8/8/8/K3R3 w - - 0 1"},
    {"white king capturable", "k3r3/8/8/8/8/8/8/4K3 b - - 0 1"},
    {"adjacent kings", "8/8/8/3kK3/8/8/8/8 w - - 0 1"},
    // Checks that one move cannot give. The library would generate illegal moves here.
    {"knight, bishop and rook checking", "4k3/8/3N4/7B/8/8/8/K3R3 b - - 0 1"},
    {"knight and pawn checking", "4k3/5P2/3N4/8/8/8/8/K7 b - - 0 1"},
    {"two knights checking", "4k3/8/3N1N2/8/8/8/8/K7 b - - 0 1"},
    {"two diagonal checkers", "4k3/8/8/1B5B/8/8/8/K7 b - - 0 1"},
    {"two diagonal checkers, one a queen", "4k3/8/8/1B5Q/8/8/8/K7 b - - 0 1"},
    // Castling field text.
    {"castling file letters", "r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1"},
    {"castling with unknown letter", "r3k2r/8/8/8/8/8/8/R3K2R w KQx - 0 1"},
    {"castling dash before letters", "r3k2r/8/8/8/8/8/8/R3K2R w -KQ - 0 1"},
    {"castling dash after letters", "r3k2r/8/8/8/8/8/8/R3K2R w KQ- - 0 1"},
    {"castling right repeated", "r3k2r/8/8/8/8/8/8/R3K2R w KK - 0 1"},
    // Castling rights without the pieces. The king or a rook is on the back rank in each case, so
    // the library alone would accept these with a dropped or a non-standard right.
    {"K without rook on h1", "4k3/8/8/8/8/8/8/4K1R1 w K - 0 1"},
    {"Q without rook on a1", "4k3/8/8/8/8/8/8/1R2K3 w Q - 0 1"},
    {"k without rook on h8", "4k1r1/8/8/8/8/8/8/4K3 w k - 0 1"},
    {"q without rook on a8", "1r2k3/8/8/8/8/8/8/4K3 w q - 0 1"},
    {"K without king on e1", "4k3/8/8/8/8/8/8/3K3R w K - 0 1"},
    {"Q without king on e1", "4k3/8/8/8/8/8/8/R4K2 w Q - 0 1"},
    {"k without king on e8", "3k3r/8/8/8/8/8/8/4K3 w k - 0 1"},
    {"q without king on e8", "r4k2/8/8/8/8/8/8/4K3 w q - 0 1"},
    {"K with an enemy rook on h1", "4k3/8/8/8/8/8/6P1/4KB1r w K - 0 1"},
    // En passant square on the wrong rank for the side to move. In the last two the other en
    // passant rules hold relative to the given square.
    {"e3 with white to move", "4k3/8/8/8/4P3/8/8/4K3 w - e3 0 1"},
    {"e6 with black to move", "4k3/8/8/4p3/8/8/8/4K3 b - e6 0 1"},
    {"e5 with white to move", "4k3/8/8/8/4p3/8/8/4K3 w - e5 0 1"},
    {"e4 with black to move", "4k3/8/8/4P3/8/8/8/4K3 b - e4 0 1"},
    // En passant square that no double push can have crossed.
    {"en passant square occupied, white", "4k3/8/4n3/3Pp3/8/8/8/4K3 w - e6 0 1"},
    {"en passant square occupied, black", "4k3/8/8/8/3pP3/4N3/8/4K3 b - e3 0 1"},
    {"no pawn to capture, white", "4k3/8/8/3P4/8/8/8/4K3 w - e6 0 1"},
    {"no pawn to capture, black", "4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1"},
    {"own pawn in place of the pushed pawn", "4k3/8/8/3PP3/8/8/8/4K3 w - e6 0 1"},
    {"knight in place of the pushed pawn", "4k3/8/8/3Pn3/8/8/8/4K3 w - e6 0 1"},
    {"origin square occupied, white", "4k3/4n3/8/3Pp3/8/8/8/4K3 w - e6 0 1"},
    {"origin square occupied, black", "4k3/8/8/8/3pP3/8/4N3/4K3 b - e3 0 1"},
    // The opponent would have been giving check already before the double push. In the first case
    // the library also offers d5e6, which opens the diagonal from b8 to the white king.
    {"check before the push, bishop, white", "1b2k3/8/8/3Pp3/8/8/7K/8 w - e6 0 1"},
    {"check before the push, bishop, black", "8/7k/8/8/3pP3/8/8/1B2K3 b - e3 0 1"},
    {"check before the push, rook", "8/1b6/7r/5Pp1/1Q5K/3R4/2k5/8 w - g6 0 5"},
    {"check before the push, queen on a diagonal", "1q2k3/8/8/3Pp3/8/8/7K/8 w - e6 0 1"},
    {"check before the push, queen on a rank", "4k3/8/8/3Pp3/8/8/q6K/8 w - e6 0 1"},
    {"check before the push, knight", "4k3/8/8/3Pp3/8/5n2/7K/8 w - e6 0 1"},
    {"check before the push, pawn", "4k3/8/8/3Pp3/8/6p1/7K/8 w - e6 0 1"},
    // Counters.
    {"halfmove clock is not a number", "4k3/8/8/8/8/8/8/4K3 w - - x 1"},
    {"halfmove clock is negative", "4k3/8/8/8/8/8/8/4K3 w - - -1 1"},
    {"halfmove clock has a suffix", "4k3/8/8/8/8/8/8/4K3 w - - 5; 1"},
    {"halfmove clock above the limit", "4k3/8/8/8/8/8/8/4K3 w - - 151 1"},
    {"halfmove clock overflows an integer", "4k3/8/8/8/8/8/8/4K3 w - - 99999999999999999999 1"},
    {"fullmove number is not a number", "4k3/8/8/8/8/8/8/4K3 w - - 0 x"},
    {"fullmove number is negative", "4k3/8/8/8/8/8/8/4K3 w - - 0 -1"},
    {"fullmove number above the limit", "4k3/8/8/8/8/8/8/4K3 w - - 0 10000"},
};

TEST(PositionFen, Rejects) {
  for (const RejectedFen& c : kRejected) {
    EXPECT_FALSE(Position::from_fen(c.fen).has_value()) << c.why << ": " << c.fen;
  }
}

TEST(Position, StartposAndQueries) {
  const Position pos = Position::startpos();
  EXPECT_EQ(pos.fen(), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  EXPECT_TRUE(pos.side_to_move() == Color::WHITE);
  EXPECT_TRUE(pos.piece_at(Square::SQ_E1) == Piece::WHITEKING);
  EXPECT_TRUE(pos.piece_at(Square::SQ_D8) == Piece::BLACKQUEEN);
  EXPECT_TRUE(pos.piece_at(Square::SQ_E4) == Piece::NONE);
  EXPECT_FALSE(pos.in_check());
  MoveList moves;
  pos.legal_moves(moves);
  EXPECT_EQ(moves.size(), 20);
  // A second call replaces the list rather than extending it.
  pos.legal_moves(moves);
  EXPECT_EQ(moves.size(), 20);

  const auto checked = Position::from_fen("4k3/8/8/8/8/8/8/K3R3 b - - 0 1");
  ASSERT_TRUE(checked.has_value());
  EXPECT_TRUE(checked->in_check());
  EXPECT_TRUE(checked->side_to_move() == Color::BLACK);
}

// UCI move text.

struct UciCase {
  const char* fen;
  const char* text;
};

TEST(PositionUci, LegalMovesRoundTrip) {
  constexpr UciCase kCases[] = {
      {"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "e2e4"},
      {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"},
      {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"},
      {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"},
      {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"},
      {"3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7e8q"},
      {"3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7d8n"},
      {"4k3/8/8/8/8/8/4p3/3R3K b - - 0 1", "e2e1r"},
      {"4k3/8/8/8/8/8/4p3/3R3K b - - 0 1", "e2d1b"},
      {"4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1", "d5e6"},
      {"4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3"},
      // A rook move that looks like castling but is not.
      {"k7/8/8/8/8/8/K7/4R3 w - - 0 1", "e1g1"},
  };
  for (const UciCase& c : kCases) {
    SCOPED_TRACE(std::string(c.fen) + " " + c.text);
    const auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    const auto move = pos->parse_uci(c.text);
    ASSERT_TRUE(move.has_value());
    EXPECT_EQ(Position::to_uci(*move), c.text);
  }
}

TEST(PositionUci, RejectsEverythingElse) {
  constexpr const char* kCastling = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
  constexpr const char* kPromotion = "3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1";
  constexpr const char* kStart = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  constexpr UciCase kCases[] = {
      {kStart, ""},
      {kStart, "e2"},
      {kStart, "e2e"},
      {kStart, "0000"},
      {kStart, "z9z9"},
      {kStart, "e2e5"},
      {kStart, "e7e5"},
      {kStart, "e2e4 "},
      {kStart, "e2e4q"},
      {kStart, "E2E4"},
      {kStart, "e1g1"},
      // King takes rook is the library's encoding, not UCI.
      {kCastling, "e1h1"},
      {kCastling, "e1a1"},
      {kPromotion, "e7e8"},
      {kPromotion, "e7e8k"},
      {kPromotion, "e7e8p"},
      {kPromotion, "e7e8Q"},
      // The pawn on e5 did not just move.
      {"4k3/8/8/3Pp3/8/8/8/4K3 w - - 0 1", "d5e6"},
      // Leaves the king in check.
      {"3rk3/8/8/8/8/8/8/4K3 w - - 0 1", "e1d1"},
  };
  for (const UciCase& c : kCases) {
    const auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value()) << c.fen;
    EXPECT_FALSE(pos->parse_uci(c.text).has_value()) << c.fen << " '" << c.text << "'";
  }
}

// Pre-move facts.

std::string name(Square sq) {
  return sq == Square::NO_SQ ? "none" : static_cast<std::string>(sq);
}

// One line per struct, so that a mismatch shows every field.
std::string describe(const MoveFacts& f) {
  return "moved " + static_cast<std::string>(f.moved) + " " + name(f.from) + " to " + name(f.to) +
         ", captured " + static_cast<std::string>(f.captured) + " on " + name(f.captured_sq) +
         ", promotion " + static_cast<std::string>(f.promotion) + ", rook " + name(f.rook_from) +
         " to " + name(f.rook_to);
}

struct FactsCase {
  const char* fen;
  const char* move;
  const char* expected;
};

TEST(PositionMoveFacts, FixedCases) {
  constexpr const char* kCastleWhite = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
  constexpr const char* kCastleBlack = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1";
  constexpr FactsCase kCases[] = {
      {"4k3/8/8/8/8/8/8/K5N1 w - - 0 1", "g1f3",
       "moved N g1 to f3, captured . on none, promotion ., rook none to none"},
      {"4k3/8/8/8/8/5p2/8/K5N1 w - - 0 1", "g1f3",
       "moved N g1 to f3, captured p on f3, promotion ., rook none to none"},
      {"4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1", "d5e6",
       "moved P d5 to e6, captured p on e5, promotion ., rook none to none"},
      {"4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3",
       "moved p d4 to e3, captured P on e4, promotion ., rook none to none"},
      {"3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7e8q",
       "moved P e7 to e8, captured . on none, promotion Q, rook none to none"},
      {"3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1", "e7d8n",
       "moved P e7 to d8, captured r on d8, promotion N, rook none to none"},
      {"4k3/8/8/8/8/8/4p3/3R3K b - - 0 1", "e2e1r",
       "moved p e2 to e1, captured . on none, promotion r, rook none to none"},
      {"4k3/8/8/8/8/8/4p3/3R3K b - - 0 1", "e2d1b",
       "moved p e2 to d1, captured R on d1, promotion b, rook none to none"},
      {kCastleWhite, "e1g1", "moved K e1 to g1, captured . on none, promotion ., rook h1 to f1"},
      {kCastleWhite, "e1c1", "moved K e1 to c1, captured . on none, promotion ., rook a1 to d1"},
      {kCastleBlack, "e8g8", "moved k e8 to g8, captured . on none, promotion ., rook h8 to f8"},
      {kCastleBlack, "e8c8", "moved k e8 to c8, captured . on none, promotion ., rook a8 to d8"},
      // An ordinary rook move is not castling.
      {kCastleWhite, "h1h8", "moved R h1 to h8, captured r on h8, promotion ., rook none to none"},
  };
  for (const FactsCase& c : kCases) {
    SCOPED_TRACE(std::string(c.fen) + " " + c.move);
    const auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    const auto move = pos->parse_uci(c.move);
    ASSERT_TRUE(move.has_value());
    EXPECT_EQ(describe(pos->move_facts(*move)), c.expected);
    EXPECT_EQ(pos->fen(), c.fen);
  }
}

// Captures and queen promotions.

std::vector<std::string> sorted_uci(const MoveList& moves) {
  std::vector<std::string> result;
  for (const Move move : moves) result.push_back(Position::to_uci(move));
  std::sort(result.begin(), result.end());
  return result;
}

// Compared sorted, because the order may differ. Sorting keeps a move generated twice visible.
void expect_tactical_moves_match(const Position& pos) {
  MoveList all;
  MoveList expected;
  pos.legal_moves(all);
  for (const Move move : all) {
    const MoveFacts facts = pos.move_facts(move);
    const bool promotes = facts.promotion != Piece::NONE;
    if (promotes ? facts.promotion.type() == PieceType::QUEEN : facts.captured != Piece::NONE) {
      expected.add(move);
    }
  }
  MoveList tactical;
  pos.legal_tactical_moves(tactical);
  EXPECT_EQ(sorted_uci(tactical), sorted_uci(expected)) << pos.fen();
}

TEST(PositionTacticalMoves, FixedPositions) {
  struct Case {
    const char* why;
    const char* fen;
    std::vector<std::string> moves;  // sorted
  };
  const std::vector<Case> cases = {
      {"en passant", "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1", {"d5e6"}},
      {"castling is no capture", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"a1a8", "h1h8"}},
      {"both promotions, white", "3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1", {"e7d8q", "e7e8q"}},
      {"both promotions, black", "4k3/8/8/8/8/8/4p3/3R3K b - - 0 1", {"e2d1q", "e2e1q"}},
      {"a quiet pawn move beside a promotion", "7k/P7/8/8/8/8/6P1/4K3 w - - 0 1", {"a7a8q"}},
      {"blocked pawn cannot promote", "n6k/P7/8/8/8/8/8/4K3 w - - 0 1", {}},
      {"pawn on its second rank", "4k3/p7/8/8/8/8/8/4K3 b - - 0 1", {}},
      {"pinned knight cannot capture", "4k3/8/8/3p4/1b6/2N5/8/4K3 w - - 0 1", {}},
      {"pinned rook captures along the pin", "4k3/4r3/8/8/8/8/2p1R3/4K3 w - - 0 1", {"e2e7"}},
      {"pinned pawn cannot promote", "8/K2P3r/8/8/8/8/8/7k w - - 0 1", {}},
      {"one capture removes the checker", "4k3/8/8/8/8/3p4/R3r3/4K2R w - - 0 1", {"a2e2"}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.why);
    const auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    MoveList tactical;
    pos->legal_tactical_moves(tactical);
    EXPECT_EQ(sorted_uci(tactical), c.moves);
    // A second call replaces the list rather than extending it.
    pos->legal_tactical_moves(tactical);
    EXPECT_EQ(sorted_uci(tactical), c.moves);
    expect_tactical_moves_match(*pos);
  }
}

TEST(PositionTacticalMoves, RandomGames) {
  testing::for_each_random_game(6, [](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [](Position& p) { expect_tactical_moves_match(p); });
  });
}

// Draw queries.

void play(Position& pos, const char* text) {
  const auto move = pos.parse_uci(text);
  ASSERT_TRUE(move.has_value()) << pos.fen() << " " << text;
  pos.make(*move);
}

TEST(PositionDraws, RepetitionDependsOnTheDistanceFromTheRoot) {
  constexpr const char* kShuffle[] = {"g1f3", "g8f6", "f3g1", "f6g8"};
  Position pos = Position::startpos();
  for (const char* move : kShuffle) {
    for (int ply = 0; ply <= 10; ++ply) EXPECT_FALSE(pos.is_repetition(ply)) << move << " " << ply;
    play(pos, move);
  }
  // Now the start position has occurred once before, 4 plies ago. At ply 4 that was the root.
  for (int ply = 0; ply <= 4; ++ply) EXPECT_FALSE(pos.is_repetition(ply)) << ply;
  for (int ply = 5; ply <= 10; ++ply) EXPECT_TRUE(pos.is_repetition(ply)) << ply;

  // Every later position of the second round has also occurred once, 4 plies earlier.
  for (const char* move : kShuffle) {
    EXPECT_FALSE(pos.is_repetition(0)) << move;
    play(pos, move);
  }
  // The third occurrence counts wherever the root is.
  for (int ply = 0; ply <= 10; ++ply) EXPECT_TRUE(pos.is_repetition(ply)) << ply;

  // Without the last move, f3g1 has been played twice, so that position occurred once before.
  pos.unmake();
  EXPECT_FALSE(pos.is_repetition(0));
  EXPECT_FALSE(pos.is_repetition(4));
  EXPECT_TRUE(pos.is_repetition(5));
}

TEST(PositionDraws, OccurredBefore) {
  Position pos = Position::startpos();
  for (const char* move : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
    EXPECT_FALSE(pos.occurred_before()) << move;
    play(pos, move);
  }
  // Unlike is_repetition, this counts an occurrence wherever it was.
  EXPECT_TRUE(pos.occurred_before());
  pos.unmake();
  EXPECT_FALSE(pos.occurred_before());
}

// The matching position is the one before a null move, so its key must have been recorded too. The
// clock starts above 0 because null moves do not advance it, and it limits how far back the
// library looks.
TEST(PositionDraws, RepetitionAcrossNullMoves) {
  auto pos = Position::from_fen("4k1n1/8/8/8/8/8/8/K2R4 w - - 10 30");
  ASSERT_TRUE(pos.has_value());
  pos->make_null();
  play(*pos, "g8f6");
  pos->make_null();
  play(*pos, "f6g8");
  for (int ply = 0; ply <= 4; ++ply) EXPECT_FALSE(pos->is_repetition(ply)) << ply;
  for (int ply = 5; ply <= 6; ++ply) EXPECT_TRUE(pos->is_repetition(ply)) << ply;
}

// A pass is a ply but does not advance the clock, and the library looks back clock + 1 plies. That
// still covers one pass since the last capture or pawn move, but not two: the first position is
// then missed. Known limit of the search with null moves (docs/decisions.md D-040).
TEST(PositionDraws, TheClockIgnoresNullMoves) {
  constexpr const char* kFen = "4k3/8/8/8/8/8/8/K2R3n w - - 0 1";
  auto one = Position::from_fen(kFen);
  ASSERT_TRUE(one.has_value());
  one->make_null();
  EXPECT_EQ(one->halfmove_clock(), 0);
  // The king loses a move in the triangle, which makes up for the pass.
  for (const char* move : {"e8e7", "d1d2", "e7f8", "d2d1", "f8e8"}) {
    EXPECT_FALSE(one->occurred_before()) << move;
    play(*one, move);
  }
  EXPECT_EQ(one->halfmove_clock(), 5);
  EXPECT_TRUE(one->occurred_before());
  EXPECT_FALSE(one->is_repetition(6));
  EXPECT_TRUE(one->is_repetition(7));

  auto two = Position::from_fen(kFen);
  ASSERT_TRUE(two.has_value());
  const std::uint64_t key = two->key();
  two->make_null();
  play(*two, "h1g3");
  two->make_null();
  play(*two, "g3h1");
  EXPECT_EQ(two->key(), key);
  EXPECT_EQ(two->halfmove_clock(), 2);
  EXPECT_FALSE(two->occurred_before());
}

// Passing gives up the en passant capture; taking the pass back returns it.
TEST(PositionDraws, ANullMoveSuspendsTheEnPassantCapture) {
  auto pos = Position::from_fen("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 2");
  ASSERT_TRUE(pos.has_value());
  ASSERT_TRUE(pos->parse_uci("d5e6").has_value());
  pos->make_null();
  play(*pos, "e8d8");
  EXPECT_FALSE(pos->parse_uci("d5e6").has_value());
  pos->unmake();
  pos->unmake_null();
  EXPECT_TRUE(pos->parse_uci("d5e6").has_value());
}

TEST(PositionDraws, InsufficientMaterial) {
  struct Case {
    const char* fen;
    bool drawn;
  };
  constexpr Case kCases[] = {
      {"4k3/8/8/8/8/8/8/4K3 w - - 0 1", true},
      {"4k3/8/8/8/8/8/8/4KN2 w - - 0 1", true},
      {"4kb2/8/8/8/8/8/8/4K3 w - - 0 1", true},
      // c1 and f8 are both dark; c1 and c8 are not.
      {"4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", true},
      {"2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1", false},
      {"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", false},
      {"4k3/8/8/8/8/8/8/R3K3 w - - 0 1", false},
  };
  for (const Case& c : kCases) {
    const auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value()) << c.fen;
    EXPECT_EQ(pos->is_insufficient_material(), c.drawn) << c.fen;
  }
}

TEST(PositionDraws, HalfmoveClock) {
  auto pos = Position::from_fen("4k3/8/8/8/8/5p2/P7/4K1N1 w - - 42 60");
  ASSERT_TRUE(pos.has_value());
  EXPECT_EQ(pos->halfmove_clock(), 42);
  play(*pos, "e1f2");
  EXPECT_EQ(pos->halfmove_clock(), 43);
  play(*pos, "e8e7");
  EXPECT_EQ(pos->halfmove_clock(), 44);
  play(*pos, "a2a3");
  EXPECT_EQ(pos->halfmove_clock(), 0);
  play(*pos, "e7e8");
  EXPECT_EQ(pos->halfmove_clock(), 1);
  play(*pos, "g1f3");
  EXPECT_EQ(pos->halfmove_clock(), 0);
}

// Misuse is caught by asserts, which only exist in debug builds.
#ifndef NDEBUG
TEST(PositionDeathTest, UnpairedCalls) {
  EXPECT_DEATH(Position::startpos().unmake(), "");
  EXPECT_DEATH(Position::startpos().unmake_null(), "");

  Position after_null = Position::startpos();
  after_null.make_null();
  EXPECT_DEATH(after_null.unmake(), "");

  Position after_move = Position::startpos();
  const auto move = after_move.parse_uci("e2e4");
  ASSERT_TRUE(move.has_value());
  after_move.make(*move);
  EXPECT_DEATH(after_move.unmake_null(), "");
}

TEST(PositionDeathTest, NullMoveMisuse) {
  auto in_check = Position::from_fen("4k3/8/8/8/8/8/8/K3R3 b - - 0 1");
  ASSERT_TRUE(in_check.has_value());
  EXPECT_DEATH(in_check->make_null(), "");
  EXPECT_DEATH(Position::startpos().make(Move(Move::NULL_MOVE)), "");
  EXPECT_DEATH(Position::startpos().move_facts(Move(Move::NULL_MOVE)), "");
}
#endif

}  // namespace
}  // namespace engine
