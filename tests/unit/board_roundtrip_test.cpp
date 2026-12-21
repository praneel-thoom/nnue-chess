// INV-B2: make then unmake restores the full board state and Zobrist key, including null moves.
// Also checks move_facts against the board that make produces.
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "support/random_games.hpp"

namespace engine {
namespace {

using Squares = std::array<Piece, 64>;

Squares read_squares(const Position& pos) {
  Squares squares;
  for (int i = 0; i < 64; ++i) squares[static_cast<std::size_t>(i)] = pos.piece_at(Square(i));
  return squares;
}

// Taken through our own API. The raw board copy is compared as well because fullyEquals covers
// what the API does not show, such as the move history used for repetition detection.
struct Snapshot {
  Squares squares;
  Color side;
  std::string fen;
  std::uint64_t key;
  chess::Board board;

  explicit Snapshot(const Position& pos)
      : squares(read_squares(pos)),
        side(pos.side_to_move()),
        fen(pos.fen()),
        key(pos.key()),
        board(pos.raw()) {}
};

void expect_restored(const Position& pos, const Snapshot& before, const std::string& what) {
  EXPECT_EQ(pos.fen(), before.fen) << what;
  EXPECT_EQ(pos.key(), before.key) << what;
  EXPECT_TRUE(pos.side_to_move() == before.side) << what;
  EXPECT_TRUE(read_squares(pos) == before.squares) << what;
  EXPECT_TRUE(pos.raw().fullyEquals(before.board)) << what;
}

Piece& at(Squares& squares, Square sq) {
  return squares[static_cast<std::size_t>(sq.index())];
}

// Applies the facts by hand, using nothing but the documented meaning of MoveFacts.
Squares apply_facts(Squares squares, const MoveFacts& facts) {
  at(squares, facts.from) = Piece::NONE;
  if (facts.captured_sq != Square::NO_SQ) at(squares, facts.captured_sq) = Piece::NONE;
  Piece rook = Piece::NONE;
  if (facts.rook_from != Square::NO_SQ) {
    rook = at(squares, facts.rook_from);
    at(squares, facts.rook_from) = Piece::NONE;
  }
  at(squares, facts.to) = facts.promotion != Piece::NONE ? facts.promotion : facts.moved;
  if (facts.rook_to != Square::NO_SQ) at(squares, facts.rook_to) = rook;
  return squares;
}

// The fields must also describe the position before the move correctly on their own.
void expect_consistent(const Position& pos, const MoveFacts& facts, const std::string& what) {
  EXPECT_TRUE(facts.moved == pos.piece_at(facts.from)) << what;
  EXPECT_TRUE(facts.moved.color() == pos.side_to_move()) << what;
  if (facts.captured_sq == Square::NO_SQ) {
    EXPECT_TRUE(facts.captured == Piece::NONE) << what;
  } else {
    EXPECT_TRUE(facts.captured == pos.piece_at(facts.captured_sq)) << what;
    EXPECT_TRUE(facts.captured.color() == ~pos.side_to_move()) << what;
  }
  EXPECT_EQ(facts.rook_from == Square::NO_SQ, facts.rook_to == Square::NO_SQ) << what;
}

TEST(BoardRoundtrip, RandomGames) {
  testing::MoveCounts counts;
  testing::for_each_random_game(6, [&](Position& pos, std::uint64_t seed) {
    std::vector<Snapshot> history;
    const auto steps = testing::play_random_game(pos, seed, [&](Position& p) {
      const Snapshot& before = history.emplace_back(p);
      MoveList moves;
      p.legal_moves(moves);
      for (const Move move : moves) {
        const std::string what = before.fen + " " + Position::to_uci(move);
        counts.add(p, move);
        const MoveFacts facts = p.move_facts(move);
        expect_consistent(p, facts, what);
        const Squares expected = apply_facts(before.squares, facts);
        p.make(move);
        EXPECT_TRUE(read_squares(p) == expected) << "move_facts disagrees with make: " << what;
        p.unmake();
        expect_restored(p, before, what);
        if (HasFailure()) return;
      }
      if (!p.in_check()) {
        ++counts.null_moves;
        p.make_null();
        EXPECT_TRUE(p.side_to_move() != before.side) << before.fen;
        p.unmake_null();
        expect_restored(p, before, before.fen + " null");
      }
    });

    // Unwind the whole game, so that restoring also works through a deep history.
    for (std::size_t i = steps.size(); i-- > 0 && !HasFailure();) {
      steps[i].is_null ? pos.unmake_null() : pos.unmake();
      expect_restored(pos, history[i], "unwinding ply " + std::to_string(i));
    }
  });
  counts.expect_all_positive();
}

struct FixedCase {
  const char* fen;
  const char* move;
  const char* after;
};

// The expected positions are written by hand, so these also show that make itself is right.
constexpr FixedCase kFixedCases[] = {
    // Castling on all four sides.
    {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1"},
    {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", "r3k2r/8/8/8/8/8/8/2KR3R b kq - 1 1"},
    {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8", "r4rk1/8/8/8/8/8/8/R3K2R w KQ - 1 2"},
    {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8", "2kr3r/8/8/8/8/8/8/R3K2R w KQ - 1 2"},
    // En passant for both colours.
    {"4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 2", "d5e6", "4k3/8/4P3/8/8/8/8/4K3 b - - 0 2"},
    {"4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3", "4k3/8/8/8/8/4p3/8/4K3 w - - 0 2"},
    // Promotions without and with capture.
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7e8q", "3rQ2k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7e8r", "3rR2k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7e8b", "3rB2k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7e8n", "3rN2k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7d8q", "3Q3k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7d8r", "3R3k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7d8b", "3B3k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"3r3k/4P3/8/8/8/8/8/4K3 w - - 5 9", "e7d8n", "3N3k/8/8/8/8/8/8/4K3 b - - 0 9"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2e1q", "4k3/8/8/8/8/8/8/3Rq2K w - - 0 10"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2e1r", "4k3/8/8/8/8/8/8/3Rr2K w - - 0 10"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2e1b", "4k3/8/8/8/8/8/8/3Rb2K w - - 0 10"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2e1n", "4k3/8/8/8/8/8/8/3Rn2K w - - 0 10"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2d1q", "4k3/8/8/8/8/8/8/3q3K w - - 0 10"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2d1r", "4k3/8/8/8/8/8/8/3r3K w - - 0 10"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2d1b", "4k3/8/8/8/8/8/8/3b3K w - - 0 10"},
    {"4k3/8/8/8/8/8/4p3/3R3K b - - 5 9", "e2d1n", "4k3/8/8/8/8/8/8/3n3K w - - 0 10"},
    // A rook captured on its castling square loses the right. In the first four cases the
    // capturing rook gives up its own right too.
    {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 3 1", "a1a8", "R3k2r/8/8/8/8/8/8/4K2R b Kk - 0 1"},
    {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 3 1", "h1h8", "r3k2R/8/8/8/8/8/8/R3K3 b Qq - 0 1"},
    {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 3 1", "a8a1", "4k2r/8/8/8/8/8/8/r3K2R w Kk - 0 2"},
    {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 3 1", "h8h1", "r3k3/8/8/8/8/8/8/R3K2r w Qq - 0 2"},
    {"r3k2r/8/8/8/3B4/8/8/R3K2R w KQkq - 3 1", "d4h8", "r3k2B/8/8/8/8/8/8/R3K2R b KQq - 0 1"},
};

TEST(BoardRoundtrip, FixedSpecialMoves) {
  for (const FixedCase& c : kFixedCases) {
    SCOPED_TRACE(std::string(c.fen) + " " + c.move);
    auto pos = Position::from_fen(c.fen);
    ASSERT_TRUE(pos.has_value());
    const Snapshot before(*pos);
    ASSERT_EQ(before.fen, c.fen);
    const auto move = pos->parse_uci(c.move);
    ASSERT_TRUE(move.has_value());
    pos->make(*move);
    EXPECT_EQ(pos->fen(), c.after);
    const auto expected = Position::from_fen(c.after);
    ASSERT_TRUE(expected.has_value());
    EXPECT_EQ(pos->key(), expected->key());
    pos->unmake();
    expect_restored(*pos, before, "after unmake");
  }
}

// A null move must also restore the en passant square that it clears.
TEST(BoardRoundtrip, NullMoveClearsAndRestoresEnPassant) {
  auto pos = Position::from_fen("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 2");
  ASSERT_TRUE(pos.has_value());
  const Snapshot before(*pos);
  pos->make_null();
  EXPECT_EQ(pos->fen(), "4k3/8/8/3Pp3/8/8/8/4K3 b - - 0 2");
  pos->unmake_null();
  expect_restored(*pos, before, "after unmake_null");
}

}  // namespace
}  // namespace engine
