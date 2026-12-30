// Parsing and formatting for the UCI loop, kept free of threads and I/O so that it can be unit
// tested on its own (docs/decisions.md D-021).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/search.hpp"

namespace engine::uci {

// "cp <score>" or "mate <moves>", negative moves when the side to move is mated.
std::string format_score(int score);

// TEMPORARY clock rule; task 19 (clock management, M8b) replaces it. `time_ms` and `inc_ms` are
// the side to move's remaining time and increment, `movestogo` is 0 if not given. Returns the
// milliseconds to spend on this move, at least 1.
std::int64_t time_budget_ms(std::int64_t time_ms, std::int64_t inc_ms, std::int64_t movestogo);

// The tokens of one `go` command. A limit that was not given is empty.
struct GoParams {
  std::optional<int> depth;              // already clamped to 1..kMaxDepth
  std::optional<std::uint64_t> nodes;    // already at least 1
  std::optional<std::int64_t> movetime;  // milliseconds
  std::optional<std::int64_t> wtime, btime, winc, binc, movestogo;
  bool infinite = false;
  // Tokens that are recognised as UCI but not supported (searchmoves, ponder, mate) or unknown.
  std::vector<std::string> ignored;
};

// A parse failure, with a message for "info string error: ...".
struct ParseError {
  std::string message;
};

// `args` is the rest of the line after "go".
std::variant<GoParams, ParseError> parse_go(std::string_view args);

// What a `go` asks of the search, given the side to move and the selected evaluation.
struct GoPlan {
  SearchLimits limits;  // depth, nodes and evaluator; the caller sets the rest
  // Milliseconds after which a timer stops the search: the smaller of movetime and the clock
  // budget. Empty if neither applies.
  std::optional<std::int64_t> deadline_ms;
  // UCI infinite mode: `bestmove` may be sent only after `stop`. Set by the token `infinite`, and
  // for a `go` without any limit that applies.
  bool infinite = false;
};

GoPlan plan_go(const GoParams& params, Color side_to_move, Evaluator evaluator);

// `args` is the rest of the line after "position". On success the position has the moves made on
// it, so that they count for repetition. On failure the message names the bad FEN or move.
std::variant<Position, ParseError> parse_position(std::string_view args);

// The engine's options (docs/decisions.md D-021).
inline constexpr int kHashDefaultMebibytes = 16;
inline constexpr int kHashMinMebibytes = 1;
// Far below TranspositionTable::kMaxMebibytes: a request comes from the user, and a failed
// allocation leaves the table off (see UciEngine::set_hash).
inline constexpr int kHashMaxMebibytes = 1024;

struct HashOption {
  int mebibytes;
};
struct EvaluatorOption {
  Evaluator evaluator;
};
// The search feature of that name (SearchFeatures::pvs).
struct PvsOption {
  bool on;
};
// SearchFeatures::null_move.
struct NullMoveOption {
  bool on;
};
// SearchFeatures::lmr.
struct LmrOption {
  bool on;
};
// SearchFeatures::aspiration.
struct AspirationOption {
  bool on;
};
using OptionValue = std::variant<HashOption, EvaluatorOption, PvsOption, NullMoveOption, LmrOption,
                                 AspirationOption, ParseError>;

// `args` is the rest of the line after "setoption". Option names and combo values are compared
// without case, as UCI asks.
OptionValue parse_setoption(std::string_view args);

// The `option` lines that `uci` prints.
std::vector<std::string> option_lines();

// The words of `text`, split on any whitespace, a trailing carriage return included.
std::vector<std::string> split_words(std::string_view text);

}  // namespace engine::uci
