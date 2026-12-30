// How much deeper than necessary a search must go before it reports a known mate exactly. Null move
// pruning and late move reductions can delay a mate, so the suites that switch them on pin this
// number for every position (docs/decisions.md D-041, D-043). Aspiration windows prune nothing by
// themselves, but they change the bounds that decide where the other two act, so the number is
// pinned with them on as well (D-045).
#pragma once

#include <gtest/gtest.h>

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

// A missed mate must still be scored as clearly won, by at least about a rook. Otherwise a search
// that misjudges the position would match a pinned kNotFound as well.
inline constexpr int kStillWinning = 500;

// The smallest extra depth, from 0, at which a search of `pos` with an empty table scores exactly
// `score`; kNotFound if there is none up to kMaxExtraDepth. In that case it also prints the last
// search. A completed depth below the limit then means that a longer mate ended the search (the
// stop rule of D-015); the full depth means that no mate that short was seen.
inline int extra_depth(const std::string& label, Position& pos, int depth, int score,
                       Evaluator evaluator, SearchFeatures features, std::size_t table_mebibytes) {
  SearchResult last;
  for (int extra = 0; extra <= kMaxExtraDepth; ++extra) {
    SearchLimits limits;
    limits.depth = depth + extra;
    limits.evaluator = evaluator;
    limits.features = features;
    TranspositionTable tt(table_mebibytes);
    last = search(pos, limits, tt);
    if (last.score == score) return extra;
  }
  std::cout << "not found " << label << " depth limit " << depth + kMaxExtraDepth
            << " completed depth " << last.depth << " score " << last.score << '\n';
  EXPECT_GE(score > 0 ? last.score : -last.score, kStillWinning) << label;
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
      extra_depth(name + " material/off", pos, depth, score, Evaluator::kMaterial, features, 0),
      extra_depth(name + " material/table", pos, depth, score, Evaluator::kMaterial, features, 16),
      extra_depth(name + " hce/off", pos, depth, score, Evaluator::kHce, features, 0),
      extra_depth(name + " hce/table", pos, depth, score, Evaluator::kHce, features, 16),
  };
  std::cout << "extra depth " << name << " base " << depth << " " << result << '\n';
  return result;
}

}  // namespace engine::testing
