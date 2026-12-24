// Which searched positions of a selfplay game become training records (INV-D3, D-006, D-030).
#pragma once

#include <cstdint>

#include "board/position.hpp"
#include "search/search.hpp"

namespace engine::datagen {

// Kept, or the first rule that drops the position, in the order the rules are checked. Each drop
// is counted per reason, so the order decides which reason a position with several gets.
enum class Verdict : std::uint8_t {
  kKept,
  // Side to move in check (INV-D3). The search never evaluates statically in check (quiescence
  // searches all evasions, D-015), so the net would learn values it is never asked for.
  kInCheck,
  // Best move is a capture, en passant included, or a promotion (INV-D3). The score rests on a
  // tactic the static evaluation cannot see and quiescence would resolve first.
  kNoisyBestMove,
  // A mate score (INV-D3): not centipawns, and the mate distance says nothing about the evaluation.
  kMateScore,
  // Ply below the early-ply bound, which also covers every random opening ply (D-006, D-030).
  // Random plies are not chosen by the search, and early positions repeat across games.
  kEarlyPly,
  // No iteration completed, so the score means nothing (SearchResult).
  kNoDepth,
  // The position occurred earlier in the game. One more occurrence would be a draw (D-018), so the
  // score depends on history the record does not hold.
  kOccurredBefore,
};

inline constexpr int kVerdictCount = 7;
// Per-reason counts are arrays of this size: a new verdict must come last and raise the count.
static_assert(static_cast<int>(Verdict::kOccurredBefore) + 1 == kVerdictCount);

const char* to_string(Verdict verdict);

struct FilterSettings {
  // Positions at plies below this, counted from the start position (ply 0), are dropped. Must be at
  // least the number of random opening plies (checked by GameSettings::valid).
  int min_ply;
};

// The verdict for the position `pos` at `ply` plies from the start, searched with result `found`.
// `pos` must hold the game's moves as history, since occurred_before() reads them, and
// `found.best_move` must be legal in `pos`. Depends on its arguments only.
Verdict classify(const Position& pos, int ply, const SearchResult& found,
                 const FilterSettings& settings);

}  // namespace engine::datagen
