#include <gtest/gtest.h>

#include <cstdint>

TEST(Smoke, SimdPathIsDefined) {
#if defined(NNUE_SIMD_NEON) || defined(NNUE_SIMD_AVX2) || defined(NNUE_SIMD_SCALAR)
  SUCCEED();
#else
  FAIL() << "No NNUE_SIMD_* definition reached the test target";
#endif
}

TEST(Smoke, Int16AccumulatorBoundArithmetic) {
  constexpr std::int64_t kHidden = 256;
  constexpr std::int64_t kQa = 255;
  constexpr std::int64_t kMaxWeight = 16000;
  EXPECT_LT(2 * kHidden * kQa * kMaxWeight, std::int64_t{1} << 31);
}
