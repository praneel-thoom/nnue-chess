#include "datagen/filter.hpp"

#include "search/score.hpp"

namespace engine::datagen {

const char* to_string(Verdict verdict) {
  switch (verdict) {
    case Verdict::kKept:
      return "kept";
    case Verdict::kInCheck:
      return "in-check";
    case Verdict::kNoisyBestMove:
      return "noisy-best-move";
    case Verdict::kMateScore:
      return "mate-score";
    case Verdict::kEarlyPly:
      return "early-ply";
    case Verdict::kNoDepth:
      return "no-depth";
    case Verdict::kOccurredBefore:
      break;
  }
  return "occurred-before";
}

Verdict classify(const Position& pos, int ply, const SearchResult& found,
                 const FilterSettings& settings) {
  if (pos.in_check()) return Verdict::kInCheck;
  // move_facts reports the pawn taken en passant, and never the rook that the library's castling
  // encoding (king takes own rook) points at, so `captured` is exactly "this move captures".
  // Under-promotions count as well: any promotion changes material at once.
  const MoveFacts facts = pos.move_facts(found.best_move);
  if (facts.captured != Piece::NONE || found.best_move.typeOf() == Move::PROMOTION) {
    return Verdict::kNoisyBestMove;
  }
  if (is_mate_score(found.score)) return Verdict::kMateScore;
  if (ply < settings.min_ply) return Verdict::kEarlyPly;
  if (found.depth == 0) return Verdict::kNoDepth;
  if (pos.occurred_before()) return Verdict::kOccurredBefore;
  return Verdict::kKept;
}

}  // namespace engine::datagen
