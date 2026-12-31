#include "eval/evaluate.hpp"

#include "eval/hce/hce.hpp"
#include "eval/material.hpp"

namespace engine {

int evaluate(const Position& pos, Evaluator evaluator) {
  // One branch per evaluation, the same at every node of a search, so it predicts perfectly and
  // costs nothing next to the evaluation itself.
  switch (evaluator) {
    case Evaluator::kMaterial:
      return evaluate_material(pos);
    case Evaluator::kUntunedHce:
      return evaluate_hce(pos, HceTables::kUntuned);
    case Evaluator::kHce:
      break;
  }
  return evaluate_hce(pos);
}

}  // namespace engine
