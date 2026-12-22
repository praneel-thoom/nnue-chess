#include "eval/material.hpp"

namespace engine {

int evaluate_material(const Position& pos) {
  // Counting own minus enemy pieces, rather than white minus black, gives the score from the side
  // to move directly, and exchanging the colours cannot change it.
  const Color us = pos.side_to_move();
  int score = 0;
  for (const auto& [type, value] : kPieceValues) {
    const int own = pos.raw().pieces(type, us).count();
    const int enemy = pos.raw().pieces(type, ~us).count();
    score += value * (own - enemy);
  }
  return score;
}

}  // namespace engine
