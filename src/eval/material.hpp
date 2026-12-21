// Material-only evaluation: the simplest baseline, kept for strength comparisons with the
// handcrafted evaluation.
#pragma once

#include "board/position.hpp"

namespace engine {

// Material balance in centipawns from the side to move: positive when that side has more.
int evaluate_material(const Position& pos);

}  // namespace engine
