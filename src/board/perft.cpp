#include "board/perft.hpp"

#include <cassert>

namespace engine {

std::uint64_t perft(Position& pos, int depth) {
  // A negative depth would never reach a base case.
  assert(depth >= 0);

  // One way to play no moves. perft_command relies on this when it is called with depth 1.
  if (depth == 0) return 1;

  // A fixed-size list on the stack: each recursion level needs its own list, and a vector
  // would add a heap allocation per node.
  MoveList moves;
  pos.legal_moves(moves);

  // Bulk counting: each legal move leads to exactly one leaf, so making them adds nothing to the
  // count. Most nodes are leaves, which makes this the main saving. See perft.hpp for what it
  // hides.
  if (depth == 1) return static_cast<std::uint64_t>(moves.size());

  // 64 bits, since the count passes 2^32 at depth 8 from the start position.
  std::uint64_t nodes = 0;
  for (const Move move : moves) {
    pos.make(move);
    nodes += perft(pos, depth - 1);
    pos.unmake();
  }
  return nodes;
}

}  // namespace engine
