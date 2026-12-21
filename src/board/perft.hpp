// Perft: counts the leaf nodes of the legal move tree, to check move generation and make/unmake.
#pragma once

#include <cstdint>

#include "board/position.hpp"

namespace engine {

// Number of legal move sequences of exactly `depth` moves from `pos`. Depth 0 counts as 1.
// `depth` must not be negative. `pos` is changed during the call and restored before it returns.
//
// Bulk counting: moves of the last ply are generated and counted, but not made. The count is the
// same by definition, but a crash, a library assert or a faulty unmake that only those moves
// trigger is not seen, and depth 1 calls neither make nor unmake. Moves of all earlier plies are
// made and unmade, and an error there usually changes the move lists below it. Errors that do not,
// such as a wrong halfmove clock or Zobrist key, are left to the tests of INV-B2 and INV-B3. The
// INV-B2 test also covers the last ply: it makes and unmakes every legal move at every ply of
// random games.
//
// Speed measured with this function must be labelled "bulk counted". It is not comparable with
// figures from engines that make every leaf move.
std::uint64_t perft(Position& pos, int depth);

}  // namespace engine
