// How much deeper than necessary a search must go before it reports a known mate exactly. Null move
// pruning can delay a mate, so its suites pin this number for every position (docs/decisions.md
// D-041).
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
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

// The largest extra depth over both evaluators, with the table off and on. Prints all four, which
// is the raw output stored under bench/results/.
inline int worst_extra_depth(const std::string& name, Position& pos, int depth, int score,
                             SearchFeatures features) {
  int worst = 0;
  std::cout << "extra depth " << name << " base " << depth;
  for (const Evaluator evaluator : {Evaluator::kMaterial, Evaluator::kHce}) {
    for (const std::size_t size : {std::size_t{0}, std::size_t{16}}) {
      const int extra = extra_depth(pos, depth, score, evaluator, features, size);
      worst = std::max(worst, extra);
      std::cout << (evaluator == Evaluator::kHce ? " hce" : " material")
                << (size == 0 ? "/off " : "/table ")
                << (extra == kNotFound ? std::string("none") : std::to_string(extra));
    }
  }
  std::cout << '\n';
  return worst;
}

}  // namespace engine::testing
