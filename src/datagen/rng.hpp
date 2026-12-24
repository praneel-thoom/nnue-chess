// Random numbers for data generation (D-030). Written here, not taken from <random>: the standard
// fixes the engines' output sequences but not the algorithms of std::uniform_int_distribution or
// std::shuffle, which differ between libc++ and libstdc++. A run on macOS and one on Linux with the
// same seed must play the same games, so both the generator and the mapping to a range are ours.
#pragma once

#include <cstdint>
#include <limits>

namespace engine::datagen {

// Vigna's splitmix64: a 64-bit counter advanced by the golden-ratio increment, then mixed. Every
// state gives a full-quality output, so nearby seeds (run seed + game index) give unrelated
// streams. Satisfies the standard's uniform random bit generator requirements, so it can be passed
// to <random> in tests; data generation itself never does.
class SplitMix64 {
 public:
  using result_type = std::uint64_t;
  // 2^64 / phi, rounded to odd.
  static constexpr std::uint64_t kGamma = 0x9E3779B97F4A7C15ULL;

  constexpr explicit SplitMix64(std::uint64_t state) : state_(state) {}

  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

  // Unsigned arithmetic wraps modulo 2^64, which the algorithm relies on.
  constexpr result_type operator()() {
    state_ += kGamma;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

 private:
  std::uint64_t state_;
};

// The seed of game `index` in a run: the output of a generator whose state is run_seed + index *
// kGamma, which is the (index + 1)-th output of SplitMix64(run_seed). It depends on the two numbers
// only, so a game can be played alone, in any order and on any thread.
constexpr std::uint64_t game_seed(std::uint64_t run_seed, std::uint64_t index) {
  return SplitMix64(run_seed + index * SplitMix64::kGamma)();
}

// A uniform integer in [0, n), n at least 1. Lemire's nearly divisionless method ("Fast Random
// Integer Generation in an Interval", 2019): the 32-bit draw x maps to floor(x * n / 2^32), and the
// draws whose low product half falls below (2^32 - n) mod n are rejected, because they are the
// surplus that would make some results one count more likely than others. The modulo is computed
// only when the low half is below n, which is rare for small n.
//
// 32 bits, not 64: n is a move count here, and a 64 x 64 product would need a 128-bit type, which
// is not standard C++. Each draw takes the high half of a 64-bit output, the better mixed half.
inline std::uint32_t uniform_below(SplitMix64& rng, std::uint32_t n) {
  std::uint64_t product = (rng() >> 32) * n;
  auto low = static_cast<std::uint32_t>(product);
  if (low < n) {
    // (2^32 - n) mod n, computed in 32 bits: unsigned negation wraps to 2^32 - n.
    const std::uint32_t threshold = (0U - n) % n;
    while (low < threshold) {
      product = (rng() >> 32) * n;
      low = static_cast<std::uint32_t>(product);
    }
  }
  return static_cast<std::uint32_t>(product >> 32);
}

}  // namespace engine::datagen
