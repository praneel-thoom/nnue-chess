// In-process self-play between two evaluators, for the HCE smoke check (docs/decisions.md D-019).
//
// Both engines are deterministic, so the games are played from fixed openings, each once with
// either colour assignment. This is a check against gross errors, not a strength measurement: it
// has no book, no clock and no statistics, and the games are not a random sample.
#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "eval/material.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace engine::testing {

// Four plies each from the start position, White to move afterwards, material equal. Written as
// UCI so that no fixture file is needed.
inline constexpr std::array<const char*, 32> kOpenings = {
    "e2e4 e7e5 g1f3 b8c6", "e2e4 c7c5 g1f3 d7d6", "e2e4 e7e6 d2d4 d7d5", "e2e4 c7c6 d2d4 d7d5",
    "d2d4 d7d5 c2c4 e7e6", "d2d4 d7d5 c2c4 c7c6", "d2d4 g8f6 c2c4 e7e6", "d2d4 g8f6 c2c4 g7g6",
    "c2c4 e7e5 b1c3 g8f6", "g1f3 d7d5 g2g3 g8f6", "e2e4 d7d5 e4d5 d8d5", "e2e4 g8f6 e4e5 f6d5",
    "e2e4 e7e5 f1c4 g8f6", "d2d4 f7f5 g2g3 g8f6", "e2e4 d7d6 d2d4 g8f6", "c2c4 c7c5 g1f3 b8c6",
    "e2e4 e7e5 g1f3 g8f6", "e2e4 e7e5 b1c3 g8f6", "e2e4 c7c5 b1c3 b8c6", "e2e4 c7c5 g1f3 e7e6",
    "e2e4 c7c5 g1f3 b8c6", "e2e4 g7g6 d2d4 f8g7", "e2e4 e7e6 d2d3 d7d5", "d2d4 d7d5 g1f3 g8f6",
    "d2d4 g8f6 g1f3 e7e6", "d2d4 g8f6 c2c4 c7c5", "d2d4 d7d5 c1f4 g8f6", "d2d4 g8f6 c1g5 e7e6",
    "c2c4 g8f6 b1c3 e7e6", "c2c4 e7e6 b1c3 d7d5", "g1f3 g8f6 c2c4 g7g6", "f2f4 d7d5 g1f3 g8f6",
};

enum class Outcome { kWhiteWins, kBlackWins, kDraw };
enum class Reason { kCheckmate, kStalemate, kFiftyMoves, kRepetition, kInsufficientMaterial, kCap };

inline const char* to_string(Outcome outcome) {
  switch (outcome) {
    case Outcome::kWhiteWins:
      return "1-0";
    case Outcome::kBlackWins:
      return "0-1";
    case Outcome::kDraw:
      break;
  }
  return "1/2-1/2";
}

inline const char* to_string(Reason reason) {
  switch (reason) {
    case Reason::kCheckmate:
      return "checkmate";
    case Reason::kStalemate:
      return "stalemate";
    case Reason::kFiftyMoves:
      return "fifty-moves";
    case Reason::kRepetition:
      return "repetition";
    case Reason::kInsufficientMaterial:
      return "insufficient-material";
    case Reason::kCap:
      break;
  }
  return "move-cap";
}

struct Adjudication {
  Outcome outcome;
  Reason reason;
};

struct MatchSettings {
  std::uint64_t nodes_per_move;
  // Plies played after the opening before the material rule decides.
  int cap_plies;
  // At least this many centipawns ahead in material at the cap wins.
  int material_margin;
  std::size_t table_mebibytes;
};

// Checked before every move, in this order. `plies` counts the moves played since the opening.
inline std::optional<Adjudication> adjudicate(const Position& pos, int plies,
                                              const MatchSettings& settings) {
  MoveList moves;
  pos.legal_moves(moves);
  if (moves.empty()) {
    if (!pos.in_check()) return Adjudication{Outcome::kDraw, Reason::kStalemate};
    const Outcome winner =
        pos.side_to_move() == Color::WHITE ? Outcome::kBlackWins : Outcome::kWhiteWins;
    return Adjudication{winner, Reason::kCheckmate};
  }
  // After the mate test: checkmate on the hundredth ply wins (docs/decisions.md D-015).
  if (pos.halfmove_clock() >= 100) return Adjudication{Outcome::kDraw, Reason::kFiftyMoves};
  if (pos.is_repetition(0)) return Adjudication{Outcome::kDraw, Reason::kRepetition};
  if (pos.is_insufficient_material()) {
    return Adjudication{Outcome::kDraw, Reason::kInsufficientMaterial};
  }
  if (plies >= settings.cap_plies) {
    // Material, not the HCE score, decides: both engines count material the same way, while the
    // HCE score would favour the HCE. Read from White, whoever is to move.
    const int from_stm = evaluate_material(pos);
    const int from_white = pos.side_to_move() == Color::WHITE ? from_stm : -from_stm;
    if (from_white >= settings.material_margin) {
      return Adjudication{Outcome::kWhiteWins, Reason::kCap};
    }
    if (from_white <= -settings.material_margin) {
      return Adjudication{Outcome::kBlackWins, Reason::kCap};
    }
    return Adjudication{Outcome::kDraw, Reason::kCap};
  }
  return std::nullopt;
}

// Makes the moves of `line` on `pos`. Returns false, with a test failure naming the move, if one is
// not legal.
inline bool apply_line(Position& pos, const std::string& line) {
  std::istringstream in(line);
  std::string text;
  while (in >> text) {
    const std::optional<Move> move = pos.parse_uci(text);
    if (!move.has_value()) {
      ADD_FAILURE() << "illegal move " << text << " in line " << line;
      return false;
    }
    pos.make(*move);
  }
  return true;
}

// FNV-1a over the UCI moves, each followed by a space. A short fingerprint of a game, so that two
// runs can be compared line by line.
inline std::uint64_t fnv1a(const std::vector<std::string>& moves) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const std::string& move : moves) {
    for (const char c : move + " ") {
      hash ^= static_cast<unsigned char>(c);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

struct GameRecord {
  Adjudication result{Outcome::kDraw, Reason::kCap};
  // Plies played after the opening.
  int plies = 0;
  std::string final_fen;
  std::vector<std::string> moves;
  // False if the opening was illegal or the search returned no legal move.
  bool valid = false;
};

inline bool is_legal(const Position& pos, Move move) {
  MoveList moves;
  pos.legal_moves(moves);
  for (const Move legal : moves) {
    if (legal == move) return true;
  }
  return false;
}

// Plays one game from the start position with `opening` made first, so that repetition counting
// sees the whole game. Each side has its own table, new for the game and kept across its moves.
inline GameRecord play_game(const std::string& opening, Evaluator white, Evaluator black,
                            const MatchSettings& settings) {
  GameRecord game;
  Position pos = Position::startpos();
  if (!apply_line(pos, opening)) return game;
  TranspositionTable white_table(settings.table_mebibytes);
  TranspositionTable black_table(settings.table_mebibytes);
  for (;;) {
    if (const auto result = adjudicate(pos, game.plies, settings)) {
      game.result = *result;
      break;
    }
    const bool white_to_move = pos.side_to_move() == Color::WHITE;
    SearchLimits limits;
    limits.nodes = settings.nodes_per_move;
    limits.evaluator = white_to_move ? white : black;
    const SearchResult found = search(pos, limits, white_to_move ? white_table : black_table);
    if (found.best_move == Move(Move::NO_MOVE) || !is_legal(pos, found.best_move)) {
      ADD_FAILURE() << "no legal move returned in " << pos.fen();
      return game;
    }
    game.moves.push_back(Position::to_uci(found.best_move));
    pos.make(found.best_move);
    ++game.plies;
  }
  game.final_fen = pos.fen();
  game.valid = true;
  return game;
}

struct ScheduledGame {
  std::size_t opening;
  Color hce_color;
};

// Each opening twice in a row, the HCE White first and Black second.
inline std::vector<ScheduledGame> schedule() {
  std::vector<ScheduledGame> games;
  for (std::size_t i = 0; i < kOpenings.size(); ++i) {
    games.push_back({i, Color::WHITE});
    games.push_back({i, Color::BLACK});
  }
  return games;
}

// Points for the HCE, in half points so that they stay integers.
inline int hce_half_points(Outcome outcome, Color hce_color) {
  if (outcome == Outcome::kDraw) return 1;
  const bool white_won = outcome == Outcome::kWhiteWins;
  return white_won == (hce_color == Color::WHITE) ? 2 : 0;
}

}  // namespace engine::testing
