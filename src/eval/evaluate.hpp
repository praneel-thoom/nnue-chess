// Choice of the static evaluation used by the search.
#pragma once

#include "board/position.hpp"

namespace engine {

// kHce is the handcrafted evaluation (docs/decisions.md D-019). kMaterial is the material-only
// baseline: the M2 SPRT measures the HCE against it, and search tests whose expected scores were
// worked out by hand from material values use it. kUntunedHce is the HCE with the tables from
// before the tuning, for the match of the tuned ones against them. It goes once that match is
// decided (D-048).
enum class Evaluator { kHce, kMaterial, kUntunedHce };

// Centipawns from the side to move.
int evaluate(const Position& pos, Evaluator evaluator);

}  // namespace engine
