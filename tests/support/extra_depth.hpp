// How much deeper than necessary a search must go before it reports a known mate exactly. Null move
// pruning can delay a mate, so its suites pin this number for every position (docs/decisions.md
// D-041).
#pragma once

#include <cstddef>
#include <iostream>
#include <ostream>
#include <string>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace engine::testing {

// Set before measuring: a mate that needs more than this is a finding, not a number to
// raise.
inline constexpr int kMaxExtraDepth = 4;
inline constexpr int kNotFound = kMaxExtraDepth + 1;

// The smallest extra depth, from 0, at which a search of `pos` with an empty table scores exactly
// `score`; kNotFound if there is none up to kMaxExtraDepth.
inline int extra_depth(Position& pos, int depth, int score, Evaluator evaluator,
                       SearchFeatures features, std::size_t table_mebibytes) {
  for (int extra = 0; extra <= kMaxExtraDepth; ++extra) {
    SearchLimits limits;
    limits.depth = depth + extra;
    limits.evaluator = evaluator;
    limits.features = features;
    TranspositionTable tt(table_mebibytes);
    if (search(pos, limits, tt).score == score) return extra;
  }
  return kNotFound;
}

// One number per configuration, so that a pin notices a change in any of them.
struct ExtraDepths {
  int material_off;
  int material_table;
  int hce_off;
  int hce_table;
  bool operator==(const ExtraDepths&) const = default;
};

inline std::ostream& operator<<(std::ostream& out, const ExtraDepths& e) {
  const auto text = [](int extra) {
    return extra == kNotFound ? std::string("none") : std::to_string(extra);
  };
  return out << "material/off " << text(e.material_off) << " material/table "
             << text(e.material_table) << " hce/off " << text(e.hce_off) << " hce/table "
             << text(e.hce_table);
}

// Both evaluators, with the table off and with a new one. Also prints the result, which is the raw
// output stored under bench/results/.
inline ExtraDepths extra_depths(const std::string& name, Position& pos, int depth, int score,
                                SearchFeatures features) {
  const ExtraDepths result = {
      extra_depth(pos, depth, score, Evaluator::kMaterial, features, 0),
      extra_depth(pos, depth, score, Evaluator::kMaterial, features, 16),
      extra_depth(pos, depth, score, Evaluator::kHce, features, 0),
      extra_depth(pos, depth, score, Evaluator::kHce, features, 16),
  };
  std::cout << "extra depth " << name << " base " << depth << " " << result << '\n';
  return result;
}

}  // namespace engine::testing
