// The order in which the search tries moves.
#include "search/move_order.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "support/random_games.hpp"

namespace engine {
namespace {

const Move kNone = Move(Move::NO_MOVE);

std::vector<std::string> ordered(const Position& pos, Move first, const Killers& killers,
                                 const History& history) {
  MoveList moves;
  pos.legal_moves(moves);
  score_moves(pos, moves, first, killers, history);
  std::vector<std::string> result;
  for (int i = 0; i < moves.size(); ++i) result.push_back(Position::to_uci(pick_move(moves, i)));
  return result;
}

std::vector<std::string> ordered(const Position& pos) {
  return ordered(pos, kNone, Killers(), History());
}

std::vector<std::string> generated(const Position& pos) {
  MoveList moves;
  pos.legal_moves(moves);
  std::vector<std::string> result;
  for (const Move move : moves) result.push_back(Position::to_uci(move));
  return result;
}

std::vector<std::string> leading(const std::vector<std::string>& moves, std::size_t count) {
  return {moves.begin(),
          moves.begin() + static_cast<std::ptrdiff_t>(std::min(count, moves.size()))};
}

Position parse(const char* fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.value_or(Position::startpos());
}

Move uci(const Position& pos, const char* text) {
  const std::optional<Move> move = pos.parse_uci(text);
  EXPECT_TRUE(move.has_value()) << text;
  return move.value_or(kNone);
}

constexpr const char* kCaptures = "4k3/8/8/3q1r2/4P3/2N5/8/4K3 w - - 0 1";
constexpr const char* kCastling = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";

TEST(MoveOrder, CapturesByVictimThenAttacker) {
  const Position pos = parse(kCaptures);
  EXPECT_EQ(leading(ordered(pos), 3), (std::vector<std::string>{"e4d5", "c3d5", "e4f5"}));
}

TEST(MoveOrder, AllRanks) {
  const Position pos = parse(kCaptures);
  Killers killers;
  killers.add(uci(pos, "c3b5"));
  History history;
  history.add_cutoff(Color::WHITE, uci(pos, "c3b1"), 3);
  // Only the side to move counts, so this must not lift c3a4.
  history.add_cutoff(Color::BLACK, uci(pos, "c3a4"), 9);
  EXPECT_EQ(leading(ordered(pos, uci(pos, "e1e2"), killers, history), 6),
            (std::vector<std::string>{"e1e2", "e4d5", "c3d5", "e4f5", "c3b5", "c3b1"}));
}

TEST(MoveOrder, KillersStayAheadOfTheHighestHistory) {
  const Position pos = parse(kCaptures);
  Killers killers;
  killers.add(uci(pos, "c3b5"));
  killers.add(uci(pos, "c3a4"));
  History history;
  for (int i = 0; i < 10000; ++i) history.add_cutoff(Color::WHITE, uci(pos, "c3b1"), 100);
  EXPECT_EQ(leading(ordered(pos, kNone, killers, history), 6),
            (std::vector<std::string>{"e4d5", "c3d5", "e4f5", "c3a4", "c3b5", "c3b1"}));
}

// A move can be quiet in one position and a capture in the next, so a killer may turn up as a
// capture. It then keeps the higher rank.
TEST(MoveOrder, AKillerThatCapturesRanksAsACapture) {
  const Position pos = parse(kCaptures);
  Killers killers;
  killers.add(uci(pos, "c3d5"));
  EXPECT_EQ(leading(ordered(pos, kNone, killers, History()), 3),
            (std::vector<std::string>{"e4d5", "c3d5", "e4f5"}));
}

TEST(MoveOrder, EnPassantIsACapture) {
  const Position pos = parse("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1");
  EXPECT_EQ(leading(ordered(pos), 1), std::vector<std::string>{"d5e6"});
}

TEST(MoveOrder, CastlingIsQuiet) {
  const Position pos = parse(kCastling);
  std::vector<std::string> first = leading(ordered(pos), 2);
  std::sort(first.begin(), first.end());
  EXPECT_EQ(first, (std::vector<std::string>{"a1a8", "h1h8"}));
  // Quiet moves without history all have the same rank, so they come in generator order.
  std::vector<std::string> expected = generated(pos);
  std::erase_if(expected, [](const std::string& m) { return m == "a1a8" || m == "h1h8"; });
  std::vector<std::string> rest = ordered(pos);
  rest.erase(rest.begin(), rest.begin() + 2);
  EXPECT_EQ(rest, expected);

  EXPECT_TRUE(is_quiet(pos, uci(pos, "e1g1")));
  EXPECT_TRUE(is_quiet(pos, uci(pos, "e1c1")));
  EXPECT_FALSE(is_quiet(pos, uci(pos, "a1a8")));
}

TEST(MoveOrder, UnderpromotionsComeLast) {
  const Position pos = parse("3r3k/4P3/8/8/8/8/8/4K3 w - - 0 1");
  const std::vector<std::string> moves = ordered(pos);
  // Three king moves, since d1 and d2 are attacked by the rook.
  ASSERT_EQ(moves.size(), 11U);
  EXPECT_EQ(leading(moves, 2), (std::vector<std::string>{"e7d8q", "e7e8q"}));
  for (std::size_t i = 2; i < 5; ++i) EXPECT_EQ(moves[i].substr(0, 2), "e1") << moves[i];
  std::vector<std::string> last(moves.begin() + 5, moves.end());
  std::sort(last.begin(), last.end());
  EXPECT_EQ(last, (std::vector<std::string>{"e7d8b", "e7d8n", "e7d8r", "e7e8b", "e7e8n", "e7e8r"}));
  for (const char* text : {"e7e8q", "e7e8n", "e7d8q", "e7d8n"}) {
    EXPECT_FALSE(is_quiet(pos, uci(pos, text))) << text;
  }
}

TEST(MoveOrder, AFirstMoveThatIsNotInTheListChangesNothing) {
  const Position pos = parse(kCaptures);
  // A legal move of another position, and the move that the table returns when it has none.
  const Move foreign = Move::make(Square::SQ_A2, Square::SQ_A4);
  EXPECT_EQ(ordered(pos, foreign, Killers(), History()), ordered(pos));
  EXPECT_EQ(ordered(pos).size(), generated(pos).size());
}

// Ordering must neither lose nor repeat a move, or the search would be wrong rather than slow.
TEST(MoveOrder, EveryMoveIsPickedOnce) {
  testing::for_each_random_game(2, [](Position& pos, std::uint64_t seed) {
    testing::play_random_game(pos, seed, [](Position& p) {
      std::vector<std::string> before = generated(p);
      std::vector<std::string> after = ordered(p);
      std::sort(before.begin(), before.end());
      std::sort(after.begin(), after.end());
      EXPECT_EQ(after, before) << p.fen();
    });
  });
}

TEST(MoveOrder, KillersKeepTheTwoLatestMoves) {
  const Move a = Move::make(Square::SQ_A2, Square::SQ_A3);
  const Move b = Move::make(Square::SQ_B2, Square::SQ_B3);
  const Move c = Move::make(Square::SQ_C2, Square::SQ_C3);
  Killers killers;
  killers.add(a);
  // A repeated killer must not push out the other one.
  killers.add(a);
  EXPECT_EQ(killers.first(), a);
  EXPECT_EQ(killers.second(), kNone);
  killers.add(b);
  EXPECT_EQ(killers.first(), b);
  EXPECT_EQ(killers.second(), a);
  killers.add(c);
  EXPECT_EQ(killers.first(), c);
  EXPECT_EQ(killers.second(), b);
}

TEST(MoveOrder, HistoryGrowsAndStaysInItsBounds) {
  const Move move = Move::make(Square::SQ_A2, Square::SQ_A3);
  const Move other = Move::make(Square::SQ_A2, Square::SQ_A4);
  History history;
  history.add_cutoff(Color::WHITE, move, 1);
  history.add_cutoff(Color::WHITE, other, 3);
  EXPECT_GT(history.value(Color::WHITE, move), 0);
  EXPECT_GT(history.value(Color::WHITE, other), history.value(Color::WHITE, move));
  EXPECT_EQ(history.value(Color::BLACK, move), 0);
  int last = history.value(Color::WHITE, move);
  for (int i = 0; i < 20000; ++i) {
    history.add_cutoff(Color::WHITE, move, 1 + i % 127);
    const int value = history.value(Color::WHITE, move);
    ASSERT_GE(value, last);
    ASSERT_LE(value, History::kMax);
    last = value;
  }
  EXPECT_GT(last, History::kMax / 2);
}

}  // namespace
}  // namespace engine
