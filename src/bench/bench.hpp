// The `bench` command: a fixed search over fixed positions whose node total is the engine's
// signature (spec INV-S1, INV-I2; docs/decisions.md D-021).
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string_view>

#include "board/position.hpp"

namespace engine {

// The depth that defines the signature, chosen by measurement as the largest whose run stays under
// about 5 s in a local Release build. Changing it, the positions or the table size changes the
// definition of `bench` and needs a decisions entry.
inline constexpr int kBenchDepth = 7;

// The table that `bench` uses, its own, cleared before each position.
inline constexpr int kBenchTableMebibytes = 16;

struct BenchPosition {
  // A FEN, or "startpos" followed by UCI moves.
  const char* setup;
};

extern const std::array<BenchPosition, 16> kBenchPositions;

// The position of an entry, with its moves made. nullopt if the setup is invalid, which a test
// rules out for every entry.
std::optional<Position> bench_position(const BenchPosition& entry);

// Searches every position at `depth` with the default evaluation on a cleared table. Writes one
// line per position and then "Nodes searched: <total>" to `out`, which is deterministic; elapsed
// time and nodes per second go to `err`. Returns the total. `depth` must be from 1 to kMaxDepth.
std::uint64_t run_bench(int depth, std::ostream& out, std::ostream& err);

// The depth argument of `bench`: empty text gives kBenchDepth; otherwise a whole number from 1 to
// kMaxDepth, else nullopt.
std::optional<int> parse_bench_depth(std::string_view text);

}  // namespace engine
