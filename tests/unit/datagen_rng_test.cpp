// Known outputs of the datagen generator and range mapping (src/datagen/rng.hpp, D-030). The
// expected values were computed by a separate implementation in Python integer arithmetic from the
// published algorithms, not by this code. The first splitmix64 output from state 0,
// 0xe220a8397b1dcdaf, is also the value printed by Vigna's reference splitmix64.c. A test here
// fails on every platform if a constant of the generator changes or if the mapping is replaced,
// for example by std::uniform_int_distribution, whose algorithm the standard leaves open.
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "datagen/rng.hpp"

namespace engine::datagen {
namespace {

std::vector<std::uint64_t> outputs(std::uint64_t state, std::size_t count) {
  SplitMix64 rng(state);
  std::vector<std::uint64_t> out;
  for (std::size_t i = 0; i < count; ++i) out.push_back(rng());
  return out;
}

TEST(DatagenRng, SplitMix64KnownOutputs) {
  EXPECT_EQ(outputs(0, 5), (std::vector<std::uint64_t>{0xe220a8397b1dcdafULL, 0x6e789e6aa1b965f4ULL,
                                                       0x06c45d188009454fULL, 0xf88bb8a8724c81ecULL,
                                                       0x1b39896a51a8749bULL}));
  EXPECT_EQ(outputs(1, 5), (std::vector<std::uint64_t>{0x910a2dec89025cc1ULL, 0xbeeb8da1658eec67ULL,
                                                       0xf893a2eefb32555eULL, 0x71c18690ee42c90bULL,
                                                       0x71bb54d8d101b5b9ULL}));
  // The state wraps around 2^64.
  EXPECT_EQ(outputs(0xFFFFFFFFFFFFFFFFULL, 5),
            (std::vector<std::uint64_t>{0xe4d971771b652c20ULL, 0xe99ff867dbf682c9ULL,
                                        0x382ff84cb27281e9ULL, 0x6d1db36ccba982d2ULL,
                                        0xb4a0472e578069aeULL}));
  EXPECT_EQ(outputs(20261224, 5),
            (std::vector<std::uint64_t>{0xc98c8bf3e5fe32b0ULL, 0xef6ae4c49c8cc2ebULL,
                                        0xb596c624c2697c34ULL, 0x87628c556a9e9667ULL,
                                        0x34c0182b21684070ULL}));
}

// Game g's seed is the (g + 1)-th output of SplitMix64(run seed), computed without the g outputs
// before it.
TEST(DatagenRng, GameSeedKnownOutputs) {
  EXPECT_EQ(game_seed(0, 0), 0xe220a8397b1dcdafULL);
  EXPECT_EQ(game_seed(0, 1), 0x6e789e6aa1b965f4ULL);
  EXPECT_EQ(game_seed(0, 2), 0x06c45d188009454fULL);
  EXPECT_EQ(game_seed(0, 65536), 0xa5535d75dd6e7a02ULL);
  EXPECT_EQ(game_seed(20261224, 0), 0xc98c8bf3e5fe32b0ULL);
  EXPECT_EQ(game_seed(20261224, 1), 0xef6ae4c49c8cc2ebULL);
  EXPECT_EQ(game_seed(20261224, 1000000), 0x4311232ba9955e57ULL);
}

struct RangeCase {
  std::uint64_t state;
  std::uint32_t n;
  std::vector<std::uint32_t> expected;
  // Generator outputs consumed; more than expected.size() when draws were rejected.
  std::size_t draws;
};

TEST(DatagenRng, UniformBelowKnownOutputs) {
  const std::vector<RangeCase> cases = {
      {1, 1, {0, 0, 0, 0}, 4},
      {1, 7, {3, 5, 6, 3, 3, 5, 6, 3, 1, 5, 2, 4}, 12},
      {2, 218, {128, 163, 129, 166, 67, 75, 158, 161, 54, 158, 74, 95}, 12},
      // n = 3 * 2^30 rejects a quarter of all draws: two of fourteen here.
      {3,
       3U << 30,
       {2255803303U, 1974529660U, 234720188U, 697199169U, 2049415529U, 435335281U, 2862762456U,
        2862153540U, 2249820301U, 2293146155U, 1546718130U, 1082333679U},
       14},
      {4,
       0xFFFFFFFFU,
       {1853088625U, 3832858217U, 3689880059U, 2112154379U, 1694710295U, 2519936095U},
       6},
      // n = 2^31 + 1 rejects about half of all draws. The first four outputs here follow 4, 5, 2
      // and 5 rejected draws in a row, so retrying once instead of looping gives other values.
      {5,
       (1U << 31) + 1,
       {403641287U, 967387892U, 972181370U, 977603122U, 246669735U, 2120565039U},
       22},
  };
  for (const RangeCase& c : cases) {
    SCOPED_TRACE(::testing::Message() << "state " << c.state << " n " << c.n);
    SplitMix64 rng(c.state);
    std::vector<std::uint32_t> got;
    for (std::size_t i = 0; i < c.expected.size(); ++i) got.push_back(uniform_below(rng, c.n));
    EXPECT_EQ(got, c.expected);
    // The generator is where it would be after `draws` outputs.
    SplitMix64 after(c.state);
    for (std::size_t i = 0; i < c.draws; ++i) after();
    EXPECT_EQ(rng(), after());
  }
}

// Every value below n appears and none at or above it. A coarse check, kept besides the known
// outputs because those fix only a few draws.
TEST(DatagenRng, UniformBelowCoversTheRange) {
  SplitMix64 rng(99);
  std::array<int, 20> counts{};
  for (int i = 0; i < 20000; ++i) {
    const std::uint32_t value = uniform_below(rng, 20);
    ASSERT_LT(value, 20U);
    ++counts[value];
  }
  for (const int count : counts) {
    // Expected 1000 each; the binomial standard deviation is about 31.
    EXPECT_GT(count, 850);
    EXPECT_LT(count, 1150);
  }
}

}  // namespace
}  // namespace engine::datagen
