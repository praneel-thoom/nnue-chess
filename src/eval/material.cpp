#include "eval/material.hpp"

namespace engine {

int evaluate_material(const Position& pos) {
  // Kings are left out: both sides always have exactly one.
  struct PieceValue {
    PieceType type;
    int value;
  };
  constexpr PieceValue kValues[] = {{PieceType::PAWN, 100},
                                    {PieceType::KNIGHT, 320},
                                    {PieceType::BISHOP, 330},
                                    {PieceType::ROOK, 500},
                                    {PieceType::QUEEN, 900}};
  // Counting own minus enemy pieces, rather than white minus black, gives the score from the side
  // to move directly, and exchanging the colours cannot change it.
  const Color us = pos.side_to_move();
  int score = 0;
  for (const auto& [type, value] : kValues) {
    const int own = pos.raw().pieces(type, us).count();
    const int enemy = pos.raw().pieces(type, ~us).count();
    score += value * (own - enemy);
  }
  return score;
}

}  // namespace engine
