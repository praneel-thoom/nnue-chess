// Handcrafted evaluation (docs/decisions.md D-019): material plus midgame and endgame
// piece-square tables, blended by game phase. Integer only and without state, so it is
// deterministic and gives the same score after a colour flip (INV-S5). The tables are fitted to
// game results (D-047, D-048).
#pragma once

#include "board/position.hpp"

namespace engine {

// Phase of the start position, and the cap after promotions.
inline constexpr int kMaxPhase = 24;

// Centipawns from the side to move: positive when that side stands better.
int evaluate_hce(const Position& pos);

// The table entries that a piece of `color` on `sq` adds, from its owner's point of view. Public
// for tests.
int pst_mg(PieceType type, Color color, Square sq);
int pst_eg(PieceType type, Color color, Square sq);

// Knights and bishops 1, rooks 2, queens 4, of both colours, capped at kMaxPhase. 0 means only
// kings and pawns are left, where the endgame tables count alone.
int game_phase(const Position& pos);

}  // namespace engine
