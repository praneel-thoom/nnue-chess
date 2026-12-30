#include "uci/uci_text.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <system_error>

#include "search/score.hpp"

namespace engine::uci {
namespace {

// from_chars rather than a stream: the stream operator accepts "+5" and stops quietly at the x of
// "5x". from_chars reports where it stopped and whether the number fits; an overflow is an error
// rather than a wrapped value.
std::optional<std::int64_t> parse_int(std::string_view text) {
  std::int64_t value = 0;
  const char* const end = text.data() + text.size();
  const auto [stop, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc{} || stop != end || text.empty()) return std::nullopt;
  return value;
}

bool equals_ignoring_case(std::string_view a, std::string_view b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
           return std::tolower(static_cast<unsigned char>(x)) ==
                  std::tolower(static_cast<unsigned char>(y));
         });
}

std::string join(const std::vector<std::string>& words, std::size_t first, std::size_t last) {
  std::string out;
  for (std::size_t i = first; i < last; ++i) {
    if (!out.empty()) out += ' ';
    out += words[i];
  }
  return out;
}

// The keywords of `go`. The move list of `searchmoves` runs up to the next one.
bool is_go_keyword(std::string_view word) {
  for (const char* k : {"depth", "nodes", "movetime", "infinite", "wtime", "btime", "winc", "binc",
                        "movestogo", "ponder", "searchmoves", "mate"}) {
    if (word == k) return true;
  }
  return false;
}

}  // namespace

std::vector<std::string> split_words(std::string_view text) {
  std::vector<std::string> words;
  std::size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])) != 0) ++i;
    const std::size_t start = i;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])) == 0) ++i;
    if (i > start) words.emplace_back(text.substr(start, i - start));
  }
  return words;
}

std::string format_score(int score) {
  if (!is_mate_score(score)) return "cp " + std::to_string(score);
  // A mate at ply p from the root scores kMate - p. The winner moves on plies 1, 3, 5, ..., so a
  // mate on ply p is the ((p + 1) / 2)-th move of the winner. The loser's plies are even, and p / 2
  // equals (p + 1) / 2 for them. Mated at the root (p = 0) gives "mate 0".
  const int plies = kMate - std::abs(score);
  const int moves = (plies + 1) / 2;
  return "mate " + std::to_string(score > 0 ? moves : -moves);
}

// Upper bound for every time value typed after `go`. 2^40 ms is about 35 years. Clamping first
// keeps every sum below 2^63, and steady_clock::now() plus the deadline far from its own limit.
constexpr std::int64_t kMaxMs = std::int64_t{1} << 40;

// TEMPORARY rule, replaced by clock management in task 19 (M8b); see docs/decisions.md D-021.
// The SPRT of queue row 18 (Test B, 10+0.1) runs on this rule unless task 19 is done first.
std::int64_t time_budget_ms(std::int64_t time_ms, std::int64_t inc_ms, std::int64_t movestogo) {
  const std::int64_t t = std::clamp<std::int64_t>(time_ms, 0, kMaxMs);
  const std::int64_t inc = std::clamp<std::int64_t>(inc_ms, 0, kMaxMs);
  // Without movestogo the game is assumed to last 30 more moves, so a sudden-death clock is never
  // used up; with it, never plan for more than 30.
  const std::int64_t moves = movestogo > 0 ? std::min<std::int64_t>(movestogo, 30) : 30;
  std::int64_t budget = t / moves + inc / 2;
  // 50 ms stay on the clock for the transfer of the move and the interface's own overhead.
  budget = std::min(budget, t - 50);
  // At least 1 ms: a search of 0 ms still returns a legal move, but a deadline of 0 reads as none.
  return std::max<std::int64_t>(budget, 1);
}

std::variant<GoParams, ParseError> parse_go(std::string_view args) {
  const std::vector<std::string> words = split_words(args);
  GoParams p;
  for (std::size_t i = 0; i < words.size(); ++i) {
    const std::string& w = words[i];
    if (w == "infinite") {
      p.infinite = true;
      continue;
    }
    if (w == "ponder") {
      p.ignored.push_back(w);
      continue;
    }
    if (w == "searchmoves") {
      // Its moves run up to the next keyword.
      p.ignored.push_back(w);
      while (i + 1 < words.size() && !is_go_keyword(words[i + 1])) ++i;
      continue;
    }
    const bool numeric = w == "depth" || w == "nodes" || w == "movetime" || w == "wtime" ||
                         w == "btime" || w == "winc" || w == "binc" || w == "movestogo" ||
                         w == "mate";
    if (!numeric) {
      p.ignored.push_back(w);
      continue;
    }
    if (i + 1 >= words.size()) return ParseError{"go: " + w + " needs a number"};
    const std::optional<std::int64_t> value = parse_int(words[++i]);
    if (!value) return ParseError{"go: " + w + " needs a number, not " + words[i]};
    const std::int64_t v = *value;
    if (w == "depth") {
      // The search asserts its depth range, so a value from the user is brought into it here.
      p.depth = static_cast<int>(std::clamp<std::int64_t>(v, 1, kMaxDepth));
    } else if (w == "nodes") {
      // Node limit 0 would stop before the root is entered; 1 still gives a legal move (INV-S3).
      p.nodes = static_cast<std::uint64_t>(std::max<std::int64_t>(v, 1));
    } else if (w == "movetime") {
      p.movetime = v;
    } else if (w == "wtime") {
      p.wtime = v;
    } else if (w == "btime") {
      p.btime = v;
    } else if (w == "winc") {
      p.winc = v;
    } else if (w == "binc") {
      p.binc = v;
    } else if (w == "movestogo") {
      p.movestogo = v;
    } else {
      p.ignored.push_back(w);  // mate N: not supported
    }
  }
  return p;
}

GoPlan plan_go(const GoParams& params, Color side_to_move, Evaluator evaluator) {
  GoPlan plan;
  plan.limits.evaluator = evaluator;
  if (params.depth) plan.limits.depth = *params.depth;
  if (params.nodes) plan.limits.nodes = *params.nodes;

  const bool white = side_to_move == Color::WHITE;
  const std::optional<std::int64_t>& time = white ? params.wtime : params.btime;
  const std::optional<std::int64_t>& inc = white ? params.winc : params.binc;
  if (time) {
    plan.deadline_ms = time_budget_ms(*time, inc.value_or(0), params.movestogo.value_or(0));
  }
  if (params.movetime) {
    const std::int64_t movetime = std::clamp<std::int64_t>(*params.movetime, 1, kMaxMs);
    plan.deadline_ms = plan.deadline_ms ? std::min(*plan.deadline_ms, movetime) : movetime;
  }
  // A `go` that limits nothing would otherwise search until the maximum depth and then send
  // `bestmove` unasked. Treating it as infinite makes it end with `stop`, as GUIs expect.
  plan.infinite = params.infinite || (!params.depth && !params.nodes && !plan.deadline_ms);
  return plan;
}

std::variant<Position, ParseError> parse_position(std::string_view args) {
  const std::vector<std::string> words = split_words(args);
  if (words.empty()) return ParseError{"position: expected startpos or fen"};

  const auto moves_at = std::find(words.begin(), words.end(), "moves");
  const std::size_t moves_index = static_cast<std::size_t>(moves_at - words.begin());

  std::optional<Position> pos;
  if (words[0] == "startpos") {
    if (moves_index != 1 && words.size() != 1) {
      return ParseError{"position: unexpected " + words[1] + " after startpos"};
    }
    pos = Position::startpos();
  } else if (words[0] == "fen") {
    const std::string fen = join(words, 1, moves_index);
    if (fen.empty()) return ParseError{"position: fen is missing"};
    pos = Position::from_fen(fen);
    if (!pos) return ParseError{"position: invalid fen " + fen};
  } else {
    return ParseError{"position: expected startpos or fen, not " + words[0]};
  }

  // Each move is made on the position itself, so the game history counts for repetition. On an
  // error the partly moved position is discarded and the caller keeps its old one.
  for (std::size_t i = moves_index + 1; i < words.size(); ++i) {
    const std::optional<Move> move = pos->parse_uci(words[i]);
    if (!move) return ParseError{"position: illegal move " + words[i]};
    pos->make(*move);
  }
  return std::move(*pos);
}

OptionValue parse_setoption(std::string_view args) {
  const std::vector<std::string> words = split_words(args);
  if (words.empty() || !equals_ignoring_case(words[0], "name")) {
    return ParseError{"setoption: expected name"};
  }
  std::size_t value_index = words.size();
  for (std::size_t i = 1; i < words.size(); ++i) {
    if (equals_ignoring_case(words[i], "value")) {
      value_index = i;
      break;
    }
  }
  // Names and values may contain spaces in UCI.
  const std::string name = join(words, 1, value_index);
  const std::string value =
      value_index < words.size() ? join(words, value_index + 1, words.size()) : std::string();

  if (equals_ignoring_case(name, "Hash")) {
    const std::optional<std::int64_t> mib = parse_int(value);
    if (!mib || *mib < kHashMinMebibytes || *mib > kHashMaxMebibytes) {
      return ParseError{"setoption: Hash needs a whole number from " +
                        std::to_string(kHashMinMebibytes) + " to " +
                        std::to_string(kHashMaxMebibytes)};
    }
    return HashOption{static_cast<int>(*mib)};
  }
  if (equals_ignoring_case(name, "Evaluator")) {
    if (equals_ignoring_case(value, "HCE")) return EvaluatorOption{Evaluator::kHce};
    if (equals_ignoring_case(value, "Material")) return EvaluatorOption{Evaluator::kMaterial};
    return ParseError{"setoption: Evaluator is HCE or Material"};
  }
  if (equals_ignoring_case(name, "PVS")) {
    if (equals_ignoring_case(value, "true")) return PvsOption{true};
    if (equals_ignoring_case(value, "false")) return PvsOption{false};
    return ParseError{"setoption: PVS is true or false"};
  }
  if (equals_ignoring_case(name, "NullMove")) {
    if (equals_ignoring_case(value, "true")) return NullMoveOption{true};
    if (equals_ignoring_case(value, "false")) return NullMoveOption{false};
    return ParseError{"setoption: NullMove is true or false"};
  }
  if (equals_ignoring_case(name, "LMR")) {
    if (equals_ignoring_case(value, "true")) return LmrOption{true};
    if (equals_ignoring_case(value, "false")) return LmrOption{false};
    return ParseError{"setoption: LMR is true or false"};
  }
  if (equals_ignoring_case(name, "Aspiration")) {
    if (equals_ignoring_case(value, "true")) return AspirationOption{true};
    if (equals_ignoring_case(value, "false")) return AspirationOption{false};
    return ParseError{"setoption: Aspiration is true or false"};
  }
  return ParseError{"setoption: unknown option " + name};
}

std::vector<std::string> option_lines() {
  return {"option name Hash type spin default " + std::to_string(kHashDefaultMebibytes) + " min " +
              std::to_string(kHashMinMebibytes) + " max " + std::to_string(kHashMaxMebibytes),
          "option name Evaluator type combo default HCE var HCE var Material",
          // The defaults are those of SearchFeatures, so that the two cannot differ.
          std::string("option name PVS type check default ") +
              (SearchFeatures{}.pvs ? "true" : "false"),
          std::string("option name NullMove type check default ") +
              (SearchFeatures{}.null_move ? "true" : "false"),
          std::string("option name LMR type check default ") +
              (SearchFeatures{}.lmr ? "true" : "false"),
          std::string("option name Aspiration type check default ") +
              (SearchFeatures{}.aspiration ? "true" : "false")};
}

}  // namespace engine::uci
