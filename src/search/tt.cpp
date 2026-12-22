#include "search/tt.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdlib>
#include <limits>

#include "search/score.hpp"

namespace engine {
namespace {

static_assert(kMate <= std::numeric_limits<std::int16_t>::max());
static_assert(kMaxDepth <= std::numeric_limits<std::uint8_t>::max());

// INV-S4. The search counts mates from the root, but the same position can be reached at different
// plies and from different roots. What belongs to the position is the distance of the mate from
// the position itself, so that is what an entry holds. Other scores do not depend on the ply.
//
// A winning mate at ply m scores kMate - m. Seen from a node at ply p it is m - p plies away and
// scores kMate - (m - p), hence the added ply. For a losing one the signs are reversed.
int from_root_to_node(int score, int ply) {
  if (!is_mate_score(score)) return score;
  return score > 0 ? score + ply : score - ply;
}

int from_node_to_root(int score, int ply) {
  if (!is_mate_score(score)) return score;
  return score > 0 ? score - ply : score + ply;
}

}  // namespace

// The shift below cannot overflow once the request is capped. This fails to compile where
// std::size_t is narrower than 41 bits, instead of wrapping there.
static_assert(TranspositionTable::kMaxMebibytes <= std::numeric_limits<std::size_t>::max() >> 20);

std::size_t TranspositionTable::bucket_count(std::size_t mebibytes) {
  // Clamped before the shift, never after: the shift itself is what wraps.
  const std::size_t bytes = std::min(mebibytes, kMaxMebibytes) << 20;
  // A power of two, so that a mask of the key gives the index. bit_floor(0) is 0, the table off.
  return std::bit_floor(bytes / sizeof(Bucket));
}

void TranspositionTable::resize(std::size_t mebibytes) {
  // Frees the old table before the new one is allocated.
  buckets_ = std::vector<Bucket>();
  generation_ = 0;
  if (mebibytes == 0) return;
  buckets_ = std::vector<Bucket>(bucket_count(mebibytes));
}

void TranspositionTable::clear() {
  for (Bucket& bucket : buckets_) bucket = Bucket();
  generation_ = 0;
}

void TranspositionTable::new_search() {
  // Wraps to 0 after 256 searches. An entry that old then looks current, which only affects how
  // soon it is replaced.
  ++generation_;
}

std::size_t TranspositionTable::index(std::uint64_t key) const {
  return static_cast<std::size_t>(key) & (buckets_.size() - 1);
}

std::optional<TTHit> TranspositionTable::probe(std::uint64_t key, int ply) const {
  if (buckets_.empty()) return std::nullopt;
  for (const Entry& entry : buckets_[index(key)].entries) {
    if (entry.bound == Bound::kNone || entry.key != key) continue;
    TTHit hit{Move(entry.move), from_node_to_root(entry.score, ply), entry.depth, entry.bound};
    // Deeper in the tree than where it was stored, a long mate can lie beyond kMaxPly. Its score
    // would no longer be recognised as a mate and would pass for a huge evaluation.
    if (is_mate_score(entry.score) && !is_mate_score(hit.score)) {
      hit.score = 0;
      hit.bound = Bound::kNone;
    }
    return hit;
  }
  return std::nullopt;
}

// Replacement goes by generation first and then by depth, within the bucket. The slot is, in this
// order:
//   1. the entry with the same key, whatever its depth or generation, so that no position has two;
//   2. an empty entry;
//   3. the shallowest entry of an older generation;
//   4. the shallowest entry of the current generation.
// The first slot wins ties. Depth decides because a deep result took more work and cuts off more.
// Generation goes before it, since deep entries of positions long past would otherwise stay
// forever. A new result is always stored: the search is most likely to need it soon.
void TranspositionTable::store(std::uint64_t key, int ply, int depth, int score, Bound bound,
                               Move move) {
  assert(depth >= 0 && depth <= kMaxDepth && std::abs(score) <= kMate && bound != Bound::kNone);
  if (buckets_.empty()) return;

  // Lower is replaced first. The depth stays below 256, so it decides only between equal classes.
  const auto priority = [&](const Entry& entry) {
    if (entry.bound == Bound::kNone) return 0;
    return (entry.generation != generation_ ? 256 : 512) + entry.depth;
  };
  // Starts at the first entry rather than at null, so the slot is never null: comparing that entry
  // with itself keeps it, and a strict < lets the first slot win ties.
  Bucket& bucket = buckets_[index(key)];
  Entry* slot = &bucket.entries[0];
  for (Entry& entry : bucket.entries) {
    if (entry.bound != Bound::kNone && entry.key == key) {
      slot = &entry;
      // The old move is a better guess than none.
      if (move == Move(Move::NO_MOVE)) move = Move(entry.move);
      break;
    }
    if (priority(entry) < priority(*slot)) slot = &entry;
  }

  slot->key = key;
  slot->move = move.move();
  slot->score = static_cast<std::int16_t>(from_root_to_node(score, ply));
  slot->depth = static_cast<std::uint8_t>(depth);
  slot->bound = bound;
  slot->generation = generation_;
}

}  // namespace engine
