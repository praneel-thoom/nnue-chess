// One selfplay game for training data (D-006, D-030): random opening plies with a balance check,
// then the search plays both sides at a fixed budget, and every searched position gets a filter
// verdict (filter.hpp). The game depends on (run seed, game index, settings, binary) only.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "board/position.hpp"
#include "datagen/filter.hpp"
#include "datagen/format.hpp"
#include "eval/evaluate.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace engine::datagen {

enum class Termination : std::uint8_t {
  kCheckmate,
  kStalemate,
  kFiftyMoves,
  kRepetition,
  kInsufficientMaterial,
  kWinAdjudication,
  kMoveCap,
};

const char* to_string(Termination termination);

struct Ending {
  Termination termination;
  // From White. Meaningless for kMoveCap, whose games are dropped whole.
  Result result;

  bool operator==(const Ending&) const = default;
};

// Win adjudication (D-006): the game is decided once the last `plies` searched positions all
// scored at least `score` centipawns from White, or all at most -`score`. With `plies` of 2 or more
// both sides' searches agree. Mate scores count as large scores.
struct WinAdjudicationSettings {
  int score;
  // 0 switches the rule off.
  int plies;
  // If false the rule only records where it would first have ended the game, and the game is
  // played on, so that its verdict can be compared with the real result.
  bool enforce;
};

class WinAdjudicator {
 public:
  explicit WinAdjudicator(const WinAdjudicationSettings& settings) : settings_(settings) {}
  // The score of the next searched position, from White.
  void add(int score_white);
  // The winner, once the rule holds.
  std::optional<Result> verdict() const;

 private:
  WinAdjudicationSettings settings_;
  // Length of the current run of scores beyond the bound in one direction, and that direction.
  int streak_ = 0;
  bool white_ahead_ = false;
};

// The end of the game in `pos`, checked before every move, in this order: checkmate, stalemate,
// halfmove clock 100, threefold repetition, insufficient material, win adjudication, move cap
// (D-030). `win` is the adjudicator's verdict if the rule is enforced, else nullopt. The move cap
// ends the game when the position's fullmove number exceeds `max_fullmove`.
std::optional<Ending> game_end(const Position& pos, std::optional<Result> win, int max_fullmove);

// The cap is below 255 full moves (D-030); 255 is also the largest fullmove number a record holds
// (format.hpp).
inline constexpr int kMaxFullmoveCap = 254;

struct GameSettings {
  Evaluator evaluator;
  // Search limits of every search, the balance check included. The table is cleared before each
  // search, so a label depends on the game's moves and these limits only (D-030).
  std::uint64_t nodes;
  int depth;
  // R: uniformly random legal plies from the start position.
  int random_plies;
  // B: the opening is drawn again while the search score after the random plies exceeds this in
  // absolute value, the search completed no iteration, or a random ply ended the game.
  int balance_bound;
  // After this many rejected openings the game is skipped.
  int opening_attempts;
  // Hard move cap: a game whose position reaches a higher fullmove number is dropped whole. At most
  // kMaxFullmoveCap.
  int max_fullmove;
  WinAdjudicationSettings win;
  // `filter.min_ply` must be at least `random_plies`, so that every random ply is dropped.
  FilterSettings filter;

  bool valid() const;
};

enum class GameStatus : std::uint8_t {
  kFinished,
  // Reached the move cap: none of its positions is written.
  kMoveCap,
  // Every opening attempt failed the balance check: no moves were kept.
  kOpeningRejected,
};

const char* to_string(GameStatus status);

// One move of the game and what was known about the position before it.
struct Ply {
  Move move;
  bool random;
  // Search result for the position. Zero for random plies, which are not searched.
  int score;  // from the side to move
  int depth;
  std::uint64_t nodes;
  Verdict verdict;
  // Nodes of the depth-1 fallback search that chose the move, 0 if there was none (D-032).
  std::uint64_t fallback_nodes = 0;
};

// Where the win rule first held, in audit mode (WinAdjudicationSettings::enforce false).
struct WinAudit {
  int ply;
  Result result;
};

struct GameRecord {
  std::uint64_t index = 0;
  std::uint64_t seed = 0;
  GameStatus status = GameStatus::kOpeningRejected;
  // Set for kFinished and kMoveCap.
  std::optional<Ending> ending;
  // Openings drawn, including the accepted one.
  int opening_attempts = 0;
  // Score of the balance search of the last opening drawn, from the side to move, if one ran.
  std::optional<int> opening_score;
  // From the start position, in order. Empty for kOpeningRejected.
  std::vector<Ply> plies;
  std::optional<WinAudit> win_audit;
};

// The search of one position of the game (D-032). `label` is the search at the run's limits on a
// cleared table: the ply's score, depth, nodes and verdict come from it alone. If it completed no
// iteration, its move would be the first legal move generated (D-015), which no search chose, so
// the move played comes from a second search on a cleared table at depth 1 with no node limit, and
// `fallback_nodes` is its node count. Otherwise the move is the label's and `fallback_nodes` is 0.
// `pos` must have a legal move.
struct LabelSearch {
  SearchResult label;
  Move move;
  std::uint64_t fallback_nodes;
};

LabelSearch search_label(Position& pos, const GameSettings& settings, TranspositionTable& tt);

// Plays game `index` of the run with seed `run_seed`. `tt` is cleared before every search; only
// its size matters. `settings` must be valid().
GameRecord play_game(std::uint64_t run_seed, std::uint64_t index, const GameSettings& settings,
                     TranspositionTable& tt);

}  // namespace engine::datagen
