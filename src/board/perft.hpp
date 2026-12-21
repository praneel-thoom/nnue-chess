// Perft: counts the leaf nodes of the legal move tree, to check move generation and make/unmake.
#pragma once

#include <cstdint>

#include "board/position.hpp"

namespace engine {

// Number of legal move sequences of exactly `depth` moves from `pos`. Depth 0 counts as 1.
// `pos` is changed during the call and restored before it returns.
std::uint64_t perft(Position& pos, int depth);

}  // namespace engine
