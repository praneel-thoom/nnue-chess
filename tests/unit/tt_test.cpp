// Transposition table: storage, replacement and the conversion of mate scores (INV-S4).
#include "search/tt.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "search/score.hpp"

namespace engine {
namespace {

const Move kNone = Move(Move::NO_MOVE);
const Move kMove = Move::make(Square::SQ_G1, Square::SQ_F3);
const Move kOther = Move::make(Square::SQ_B1, Square::SQ_C3);

// Keys that differ only in the high bits share a bucket at every size used here.
constexpr std::uint64_t key(int i) {
  return 12345 + (static_cast<std::uint64_t>(i) << 40);
}

// Depth of the entry, or -1 if there is none.
int depth_of(const TranspositionTable& tt, std::uint64_t k) {
  const std::optional<TTHit> hit = tt.probe(k, 0);
  return hit.has_value() ? hit->depth : -1;
}

void store_depth(TranspositionTable& tt, std::uint64_t k, int depth) {
  tt.store(k, 0, depth, 0, Bound::kExact, kMove);
}

TEST(TranspositionTable, KeepsEveryField) {
  TranspositionTable tt(1);
  EXPECT_FALSE(tt.probe(key(1), 0).has_value());
  for (const Bound bound : {Bound::kUpper, Bound::kLower, Bound::kExact}) {
    tt.store(key(1), 3, 127, -250, bound, kMove);
    const std::optional<TTHit> hit = tt.probe(key(1), 3);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->move, kMove);
    EXPECT_EQ(hit->score, -250);
    EXPECT_EQ(hit->depth, 127);
    EXPECT_EQ(hit->bound, bound);
  }
  EXPECT_FALSE(tt.probe(key(2), 3).has_value()) << "another key in the same bucket";
}

// An empty entry has key 0 too, so it must be told apart by something else.
TEST(TranspositionTable, KeyZeroIsAnOrdinaryKey) {
  TranspositionTable tt(1);
  EXPECT_FALSE(tt.probe(0, 0).has_value());
  store_depth(tt, 0, 5);
  EXPECT_EQ(depth_of(tt, 0), 5);
}

TEST(TranspositionTable, UsesAllBuckets) {
  // 3 is not a power of two.
  for (const std::size_t size : {1, 3}) {
    TranspositionTable tt(size);
    constexpr std::uint64_t kKeys = 10000;
    for (std::uint64_t k = 0; k < kKeys; ++k) store_depth(tt, k, 1);
    for (std::uint64_t k = 0; k < kKeys; ++k) ASSERT_EQ(depth_of(tt, k), 1) << k;
    // The largest index.
    store_depth(tt, ~std::uint64_t{0}, 2);
    EXPECT_EQ(depth_of(tt, ~std::uint64_t{0}), 2);
  }
}

TEST(TranspositionTable, SizeZeroStoresNothing) {
  TranspositionTable tt(0);
  tt.new_search();
  store_depth(tt, key(1), 5);
  EXPECT_FALSE(tt.probe(key(1), 0).has_value());
  tt.clear();
  tt.resize(1);
  store_depth(tt, key(1), 5);
  EXPECT_EQ(depth_of(tt, key(1)), 5);
}

TEST(TranspositionTable, ClearAndResizeEmptyTheTable) {
  TranspositionTable tt(1);
  store_depth(tt, key(1), 5);
  tt.clear();
  EXPECT_FALSE(tt.probe(key(1), 0).has_value());
  store_depth(tt, key(1), 5);
  tt.resize(1);
  EXPECT_FALSE(tt.probe(key(1), 0).has_value());
}

// The size can come from the user. Computing the byte count of a huge request must not wrap around,
// which would silently give a tiny table. Only the count is checked, since allocating the capped
// size is not possible here.
TEST(TranspositionTable, HugeSizesAreCappedNotWrapped) {
  // A mebibyte holds 2^20 / 64 buckets of 64 bytes.
  constexpr std::size_t kPerMebibyte = 16384;
  EXPECT_EQ(TranspositionTable::bucket_count(0), 0U);
  EXPECT_EQ(TranspositionTable::bucket_count(1), kPerMebibyte);
  // Not a power of two: rounded down.
  EXPECT_EQ(TranspositionTable::bucket_count(3), 2 * kPerMebibyte);

  constexpr std::size_t kMax = TranspositionTable::kMaxMebibytes;
  const std::size_t capped = kMax * kPerMebibyte;
  EXPECT_EQ(TranspositionTable::bucket_count(kMax), capped);
  for (const std::size_t mebibytes :
       {kMax + 1, 2 * kMax, std::numeric_limits<std::size_t>::max() >> 20,
        (std::numeric_limits<std::size_t>::max() >> 20) + 1,
        std::numeric_limits<std::size_t>::max()}) {
    SCOPED_TRACE(mebibytes);
    EXPECT_EQ(TranspositionTable::bucket_count(mebibytes), capped);
  }
}

// Replacement. A bucket has four entries.

TEST(TranspositionTable, ReplacesTheEntryWithTheSameKeyFirst) {
  TranspositionTable tt(1);
  // The second store must not take one of the three empty entries.
  store_depth(tt, key(1), 9);
  store_depth(tt, key(1), 2);
  for (int i = 2; i <= 4; ++i) store_depth(tt, key(i), i);
  EXPECT_EQ(depth_of(tt, key(1)), 2);
  for (int i = 2; i <= 4; ++i) EXPECT_EQ(depth_of(tt, key(i)), i);

  // Not even an old and shallow entry is taken instead.
  tt.new_search();
  store_depth(tt, key(4), 7);
  for (int i = 1; i <= 3; ++i) EXPECT_NE(depth_of(tt, key(i)), -1) << i;
  EXPECT_EQ(depth_of(tt, key(4)), 7);
}

TEST(TranspositionTable, ReplacesAnEmptyEntryBeforeAnOldOne) {
  TranspositionTable tt(1);
  store_depth(tt, key(1), 1);
  tt.new_search();
  for (int i = 2; i <= 4; ++i) store_depth(tt, key(i), 5);
  for (int i = 1; i <= 4; ++i) EXPECT_NE(depth_of(tt, key(i)), -1) << i;
}

TEST(TranspositionTable, ReplacesTheShallowestOldEntryNext) {
  TranspositionTable tt(1);
  store_depth(tt, key(1), 9);
  store_depth(tt, key(2), 8);
  tt.new_search();
  store_depth(tt, key(3), 1);
  store_depth(tt, key(4), 2);
  // Both old entries go first, the shallower one before the deeper, although the current entries
  // are shallower than either.
  store_depth(tt, key(5), 3);
  EXPECT_EQ(depth_of(tt, key(2)), -1);
  EXPECT_EQ(depth_of(tt, key(1)), 9);
  store_depth(tt, key(6), 3);
  EXPECT_EQ(depth_of(tt, key(1)), -1);
  for (int i = 3; i <= 6; ++i) EXPECT_NE(depth_of(tt, key(i)), -1) << i;
}

TEST(TranspositionTable, ReplacesTheShallowestCurrentEntryLast) {
  TranspositionTable tt(1);
  const int depths[] = {5, 3, 7, 3};
  for (int i = 0; i < 4; ++i) store_depth(tt, key(i), depths[i]);
  // Shallower than all the others, and stored nevertheless. Of the two equal entries the first
  // is taken.
  store_depth(tt, key(4), 1);
  EXPECT_EQ(depth_of(tt, key(4)), 1);
  EXPECT_EQ(depth_of(tt, key(1)), -1);
  EXPECT_EQ(depth_of(tt, key(0)), 5);
  EXPECT_EQ(depth_of(tt, key(2)), 7);
  EXPECT_EQ(depth_of(tt, key(3)), 3);
}

TEST(TranspositionTable, KeepsTheOldMoveIfTheNewResultHasNone) {
  TranspositionTable tt(1);
  tt.store(key(1), 0, 3, 10, Bound::kLower, kMove);
  tt.store(key(1), 0, 4, 20, Bound::kUpper, kNone);
  std::optional<TTHit> hit = tt.probe(key(1), 0);
  ASSERT_TRUE(hit.has_value());
  EXPECT_EQ(hit->move, kMove);
  EXPECT_EQ(hit->score, 20);
  EXPECT_EQ(hit->depth, 4);
  EXPECT_EQ(hit->bound, Bound::kUpper);
  tt.store(key(1), 0, 4, 20, Bound::kExact, kOther);
  hit = tt.probe(key(1), 0);
  ASSERT_TRUE(hit.has_value());
  EXPECT_EQ(hit->move, kOther);

  // The move of another position must not be passed on.
  for (int i = 2; i <= 5; ++i) tt.store(key(i), 0, 9, 0, Bound::kUpper, kNone);
  for (int i = 2; i <= 5; ++i) {
    hit = tt.probe(key(i), 0);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->move, kNone);
  }
}

// Mate scores. The expected values follow from the distances: a mate at ply m, seen from a node at
// ply p, is m - p plies away, and lies at ply q + m - p when the node is reached at ply q.
TEST(TranspositionTable, ConvertsMateScores) {
  struct Case {
    int stored;
    int store_ply;
    int probe_ply;
    int expected;
  };
  constexpr Case kCases[] = {
      {kMate - 5, 3, 3, kMate - 5},
      {kMate - 5, 3, 1, kMate - 3},
      {kMate - 5, 3, 7, kMate - 9},
      {-(kMate - 6), 4, 2, -(kMate - 4)},
      {250, 3, 7, 250},
      {-250, 3, 7, -250},
      // The longest mate that is still a mate score.
      {kMate - 121, 1, 8, kMate - kMaxPly},
      {-(kMate - 121), 1, 8, -(kMate - kMaxPly)},
  };
  TranspositionTable tt(1);
  for (const Case& c : kCases) {
    SCOPED_TRACE(std::to_string(c.stored) + " from ply " + std::to_string(c.store_ply) + " to " +
                 std::to_string(c.probe_ply));
    tt.store(key(1), c.store_ply, 4, c.stored, Bound::kLower, kMove);
    const std::optional<TTHit> hit = tt.probe(key(1), c.probe_ply);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->score, c.expected);
    EXPECT_EQ(hit->bound, Bound::kLower);
  }
}

TEST(TranspositionTable, AMateBeyondTheMaximumPlyGivesOnlyTheMove) {
  for (const int score : {kMate - 121, -(kMate - 121)}) {
    TranspositionTable tt(1);
    tt.store(key(1), 1, 4, score, Bound::kExact, kMove);
    const std::optional<TTHit> hit = tt.probe(key(1), 10);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->bound, Bound::kNone);
    EXPECT_EQ(hit->move, kMove);
  }
}

}  // namespace
}  // namespace engine
