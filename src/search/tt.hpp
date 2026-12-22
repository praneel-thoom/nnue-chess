// Transposition table: search results by position, kept between searches (docs/decisions.md D-018).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "board/position.hpp"

namespace engine {

// What a stored score says about the exact one.
enum class Bound : std::uint8_t {
  kNone,   // nothing; only the move is of use
  kUpper,  // the exact score is at most this
  kLower,  // the exact score is at least this
  kExact,
};

struct TTHit {
  // Best move found, or NO_MOVE. Not checked for legality.
  Move move;
  int score;
  int depth;
  Bound bound;
};

// Single threaded. The caller owns the table and may keep it between searches, for example during
// a game.
class TranspositionTable {
 public:
  // Uses the largest power of two that fits, at most kMaxMebibytes. Size 0 switches the table
  // off: nothing is stored and nothing is found.
  explicit TranspositionTable(std::size_t mebibytes) { resize(mebibytes); }
  // Larger requests are reduced to this. 1 TiB is far beyond the memory of current machines, so
  // the cap is not meant to limit a real request. Its purpose is the byte count: a request comes
  // from the user, and without a bound, mebibytes * 2^20 wraps around for huge values and silently
  // gives a tiny table. The cap keeps the product within std::size_t (see tt.cpp).
  static constexpr std::size_t kMaxMebibytes = std::size_t{1} << 20;
  // Number of buckets that resize(mebibytes) allocates: the largest power of two whose size is at
  // most min(mebibytes, kMaxMebibytes) MiB. Public so that the cap can be tested without
  // allocating it.
  static std::size_t bucket_count(std::size_t mebibytes);
  // Also clears the table.
  void resize(std::size_t mebibytes);
  // Afterwards the table is as if newly constructed.
  void clear();
  // Starts a new generation. Entries of earlier generations are replaced first.
  void new_search();

  // `ply` is the distance of the position from the root of the current search. Scores go in and
  // come out as the search uses them, with mates counted from the root (INV-S4).
  std::optional<TTHit> probe(std::uint64_t key, int ply) const;
  // `move` is NO_MOVE if the best move is not known.
  void store(std::uint64_t key, int ply, int depth, int score, Bound bound, Move move);

 private:
  struct Entry {
    // All 64 bits, although the bucket index already fixes the low ones: there is room, and a
    // wrong hit then needs two positions with the same full key.
    std::uint64_t key = 0;
    std::uint16_t move = Move::NO_MOVE;
    // Mates are counted from this position, not from the root.
    std::int16_t score = 0;
    std::uint8_t depth = 0;
    // kNone marks an empty entry, so no key value has to be reserved for that.
    Bound bound = Bound::kNone;
    std::uint8_t generation = 0;
    std::uint8_t unused = 0;
  };
  static_assert(sizeof(Entry) == 16);

  // 64 bytes, the usual size of a cache line, so that a probe touches one line.
  struct alignas(64) Bucket {
    std::array<Entry, 4> entries;
  };
  static_assert(sizeof(Bucket) == 64);

  std::size_t index(std::uint64_t key) const;

  // Empty if the table is off, else a power of two in number.
  std::vector<Bucket> buckets_;
  std::uint8_t generation_ = 0;
};

}  // namespace engine
