// INV-B3: the incrementally maintained Zobrist key equals the key computed from scratch.
//
// Comparing with raw().zobrist() alone is not enough: it recomputes from the board's own state, so
// it agrees even when that state holds an en passant square that a FEN of the same position would
// not. These tests therefore also compare with the key of the reparsed FEN, and with published
// Polyglot keys as an outside reference (docs/decisions.md D-013).
#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <string>

#include "board/position.hpp"
#include "support/random_games.hpp"

namespace engine {
namespace {

void expect_key_matches_scratch(const Position& pos) {
  const std::string fen = pos.fen();
  EXPECT_EQ(pos.key(), pos.raw().zobrist()) << fen;
  const auto reparsed = Position::from_fen(fen);
  ASSERT_TRUE(reparsed.has_value()) << fen;
  EXPECT_EQ(reparsed->fen(), fen);
  EXPECT_EQ(pos.key(), reparsed->key()) << fen;
}

// Plays UCI moves. Fails the test, and stops, at the first move that is not legal.
void play(Position& pos, std::initializer_list<const char*> moves) {
  for (const char* text : moves) {
    const auto move = pos.parse_uci(text);
    ASSERT_TRUE(move.has_value()) << text << " in " << pos.fen();
    pos.make(*move);
  }
}

std::uint64_t key_of(const char* fen) {
  const auto pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? pos->key() : 0;
}

TEST(Zobrist, RandomGames) {
  testing::MoveCounts counts;
  testing::for_each_random_game(6, [&](Position& start, std::uint64_t seed) {
    testing::play_random_game(start, seed, [&](Position& pos) {
      expect_key_matches_scratch(pos);
      MoveList moves;
      pos.legal_moves(moves);

      // The en passant square is recorded exactly when a legal en passant capture exists.
      bool can_capture_en_passant = false;
      for (const Move move : moves) can_capture_en_passant |= move.typeOf() == Move::ENPASSANT;
      EXPECT_EQ(pos.raw().enpassantSq() != Square::NO_SQ, can_capture_en_passant) << pos.fen();

      // Every legal move is checked, not only the one played, so that rare cases are met often.
      for (const Move move : moves) {
        counts.add(pos, move);
        pos.make(move);
        expect_key_matches_scratch(pos);
        pos.unmake();
        if (HasFailure()) return;
      }
      if (!pos.in_check()) {
        ++counts.null_moves;
        pos.make_null();
        expect_key_matches_scratch(pos);
        pos.unmake_null();
      }
    });
  });
  counts.expect_all_positive();
}

// Test keys from the published Polyglot book format description, section "Test data":
// http://hgm.nubati.net/book_format.html
//
// Polyglot counts an en passant file whenever a pawn stands next to the pushed pawn, even if the
// capture is illegal, while this engine requires a legal capture. The two rules agree on all nine
// positions: either the capture is legal (f6, c3) or no pawn is adjacent (e3, d6).
struct PublishedKey {
  const char* move;  // played from the previous position in the list
  const char* fen;
  std::uint64_t key;
};

constexpr PublishedKey kPublishedMainLine[] = {
    {"e2e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", 0x823c9b50fd114196},
    {"d7d5", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", 0x0756b94461c50fb0},
    {"e4e5", "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2", 0x662fafb965db29d4},
    {"f7f5", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 0x22a48b5a8e47ff78},
    {"e1e2", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPPKPPP/RNBQ1BNR b kq - 0 3", 0x652a607ca3f242c1},
    {"e8f7", "rnbq1bnr/ppp1pkpp/8/3pPp2/8/8/PPPPKPPP/RNBQ1BNR w - - 0 4", 0x00fdd303c946bdd9},
};

TEST(Zobrist, PublishedPolyglotKeys) {
  constexpr std::uint64_t kStartKey = 0x463b96181691fc9c;
  EXPECT_EQ(Position::startpos().key(), kStartKey);
  EXPECT_EQ(key_of("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), kStartKey);

  // Reached both by parsing the FEN and by playing the moves.
  Position pos = Position::startpos();
  for (const PublishedKey& p : kPublishedMainLine) {
    SCOPED_TRACE(p.fen);
    EXPECT_EQ(key_of(p.fen), p.key);
    play(pos, {p.move});
    if (HasFatalFailure()) return;
    EXPECT_EQ(pos.key(), p.key);
  }

  Position flank = Position::startpos();
  play(flank, {"a2a4", "b7b5", "h2h4", "b5b4", "c2c4"});
  if (HasFatalFailure()) return;
  EXPECT_EQ(flank.key(), 0x3c8123ea7b067637);
  EXPECT_EQ(key_of("rnbqkbnr/p1pppppp/8/8/PpP4P/8/1P1PPPP1/RNBQKBNR b KQkq c3 0 3"),
            0x3c8123ea7b067637);
  play(flank, {"b4c3", "a1a3"});
  if (HasFatalFailure()) return;
  EXPECT_EQ(flank.key(), 0x5c3f9b829b279560);
  EXPECT_EQ(key_of("rnbqkbnr/p1pppppp/8/8/P6P/R1p5/1P1PPPP1/1NBQKBNR b Kkq - 0 4"),
            0x5c3f9b829b279560);
}

// A pawn stands next to the pushed pawn, but taking it would expose the capturing side's king.
// The square must not be recorded, or this position would have two keys.
TEST(Zobrist, IllegalEnPassantIsNotRecorded) {
  struct Case {
    const char* fen;
    const char* push;
    const char* after;
  };
  constexpr Case kCases[] = {
      // The capturing pawn is pinned on the d-file.
      {"3k4/8/8/8/3p4/8/4P3/3RK3 w - - 0 1", "e2e4", "3k4/8/8/8/3pP3/8/8/3RK3 b - - 0 1"},
      {"3rk3/4p3/8/3P4/8/8/8/3K4 b - - 0 1", "e7e5", "3rk3/8/8/3Pp3/8/8/8/3K4 w - - 0 2"},
      // The capture would remove both pawns between king and rook on one rank.
      {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "e2e4",
       "8/2p5/3p4/KP5r/1R2Pp1k/8/6P1/8 b - - 0 1"},
      {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1", "c7c5",
       "8/8/3p4/KPp4r/1R3p1k/8/4P1P1/8 w - - 0 2"},
  };
  for (const Case& c : kCases) {
    SCOPED_TRACE(std::string(c.fen) + " " + c.push);
    auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    play(*pos, {c.push});
    if (HasFatalFailure()) return;
    EXPECT_EQ(pos->fen(), c.after);
    expect_key_matches_scratch(*pos);
  }
}

TEST(Zobrist, LegalEnPassantIsRecorded) {
  auto pos = Position::from_fen("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1");
  ASSERT_TRUE(pos.has_value());
  play(*pos, {"e2e4"});
  if (HasFatalFailure()) return;
  EXPECT_EQ(pos->fen(), "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1");
  EXPECT_TRUE(pos->parse_uci("d4e3").has_value());
  expect_key_matches_scratch(*pos);
}

TEST(Zobrist, MoveOrderDoesNotMatter) {
  Position a = Position::startpos();
  Position b = Position::startpos();
  play(a, {"g1f3", "g8f6", "b1c3", "b8c6"});
  play(b, {"b1c3", "b8c6", "g1f3", "g8f6"});
  if (HasFatalFailure()) return;
  EXPECT_EQ(a.fen(), b.fen());
  EXPECT_EQ(a.key(), b.key());
  EXPECT_NE(a.key(), Position::startpos().key());
}

TEST(Zobrist, EachStateComponentChangesTheKey) {
  const std::uint64_t all_rights = key_of("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
  EXPECT_NE(all_rights, key_of("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"));
  EXPECT_NE(all_rights, key_of("r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1"));
  EXPECT_NE(all_rights, key_of("r3k2r/8/8/8/8/8/8/R3K2R w Kkq - 0 1"));
  EXPECT_NE(all_rights, key_of("r3k2r/8/8/8/8/8/8/R3K2R w KQq - 0 1"));
  EXPECT_NE(all_rights, key_of("r3k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1"));

  // White can capture on d6 or on f6, depending on which pawn moved last.
  const std::uint64_t none = key_of("4k3/8/8/3pPp2/8/8/8/4K3 w - - 0 1");
  const std::uint64_t d6 = key_of("4k3/8/8/3pPp2/8/8/8/4K3 w - d6 0 1");
  const std::uint64_t f6 = key_of("4k3/8/8/3pPp2/8/8/8/4K3 w - f6 0 1");
  EXPECT_NE(none, d6);
  EXPECT_NE(none, f6);
  EXPECT_NE(d6, f6);

  // The move counters are not part of the key.
  EXPECT_EQ(none, key_of("4k3/8/8/3pPp2/8/8/8/4K3 w - - 7 30"));
}

}  // namespace
}  // namespace engine
