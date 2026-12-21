// The UCI `perft <depth> [fen]` command: leaf counts per root move, for debugging move generation.
#pragma once

#include <istream>
#include <ostream>

#include "board/position.hpp"

namespace engine {

// `args` is the rest of the input line after the word "perft": a whole number from 1 to 8, then
// optionally a FEN. With a FEN the count starts there and `pos` is not used; otherwise it starts
// from `pos`. A bad depth, or a FEN that Position::from_fen rejects, gives a single error line.
//
// Writes one line per root move ("e2e4: 20") sorted by move text, an empty line, and the total
// ("Nodes searched: 400"). Timing is left out so that two outputs can be compared with diff.
//
// Blocks until the count is complete. `pos` is restored before it returns. Does not flush `out`.
void perft_command(Position& pos, std::istream& args, std::ostream& out);

}  // namespace engine
