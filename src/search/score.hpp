// Score constants shared by the search and its tests (docs/decisions.md D-015).
#pragma once

namespace engine {

// Scores are plain ints in centipawns, from the side to move. Every value below fits in int16,
// which the transposition table entry relies on and the training data record will need.

// Longest line from the root, in plies. The main search reaches at most kMaxDepth, and quiescence
// may go one ply further before it is cut off.
inline constexpr int kMaxPly = 128;
inline constexpr int kMaxDepth = kMaxPly - 1;

inline constexpr int kDraw = 0;

// Being mated at ply p from the root scores -(kMate - p). Counting from the root makes a shorter
// mate score higher for the winner and a longer one better for the loser, so the search neither
// postpones a mate forever nor gives up early. Scores of at least kMate - kMaxPly in absolute
// value are mate scores; an evaluation must stay below that.
inline constexpr int kMate = 32000;

// True for a mate within kMaxPly plies, for either side.
constexpr bool is_mate_score(int score) {
  return score >= kMate - kMaxPly || score <= -(kMate - kMaxPly);
}

// Larger than any score, so the first move searched always improves on -kInfinity. It is not
// INT_MIN because windows are negated, and negating INT_MIN overflows.
inline constexpr int kInfinity = kMate + 1;

}  // namespace engine
