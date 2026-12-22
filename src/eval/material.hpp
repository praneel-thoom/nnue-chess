// Material-only evaluation: the simplest baseline, kept for strength comparisons with the
// handcrafted evaluation.
#pragma once

#include <array>

#include "board/position.hpp"

namespace engine {

struct PieceValue {
  PieceType type;
  int value;
};

// Centipawns. Kings are left out: both sides always have exactly one. In the header so that the
// handcrafted evaluation, which uses the same values (docs/decisions.md D-019), can bound its
// scores at compile time.
inline constexpr std::array<PieceValue, 5> kPieceValues = {{{PieceType::PAWN, 100},
                                                            {PieceType::KNIGHT, 320},
                                                            {PieceType::BISHOP, 330},
                                                            {PieceType::ROOK, 500},
                                                            {PieceType::QUEEN, 900}}};

// Material balance in centipawns from the side to move: positive when that side has more.
int evaluate_material(const Position& pos);

}  // namespace engine
