#include "uci/perft_command.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "board/perft.hpp"

namespace engine {
namespace {

// The command cannot be interrupted, so the limit catches typing errors such as 66 for 6. It also
// keeps the total within 64 bits: no reachable position has more than 218 legal moves, and 218^8
// is about 5.1e18, below 2^64 (about 1.8e19). A FEN may describe an unreachable position, but a
// move list holds at most 256 moves, so 2^64 would need a full list at every node.
constexpr int kMaxDepth = 8;

// Reads the first word of `args` only.
std::optional<int> parse_depth(std::istream& args) {
  std::string text;
  if (!(args >> text)) return std::nullopt;

  // from_chars rather than `args >> depth`: the stream operator accepts "+2" and stops quietly at
  // the x of "2x". from_chars reports where it stopped and whether the number fits.
  int depth = 0;
  const char* const end = text.data() + text.size();
  const auto [stop, error] = std::from_chars(text.data(), end, depth);
  if (error != std::errc{} || stop != end) return std::nullopt;
  if (depth < 1 || depth > kMaxDepth) return std::nullopt;
  return depth;
}

// The remaining words, joined by single spaces. Reading words drops extra whitespace, including a
// trailing carriage return, which would otherwise count as part of the last FEN field.
std::string read_rest(std::istream& args) {
  std::string rest;
  std::string word;
  while (args >> word) {
    if (!rest.empty()) rest += ' ';
    rest += word;
  }
  return rest;
}

struct RootMove {
  std::string text;
  Move move;
};

void write_divide(Position& pos, int depth, std::ostream& out) {
  MoveList moves;
  pos.legal_moves(moves);
  std::vector<RootMove> root;
  root.reserve(static_cast<std::size_t>(moves.size()));
  for (const Move move : moves) root.push_back({Position::to_uci(move), move});
  // Generation order is specific to the library. Sorted text can be compared with other engines.
  std::sort(root.begin(), root.end(),
            [](const RootMove& a, const RootMove& b) { return a.text < b.text; });

  std::uint64_t total = 0;
  for (const RootMove& entry : root) {
    pos.make(entry.move);
    // The root move is the first of the `depth` moves, so depth 1 asks perft for depth 0.
    const std::uint64_t nodes = perft(pos, depth - 1);
    pos.unmake();
    out << entry.text << ": " << nodes << '\n';
    total += nodes;
  }
  out << "\nNodes searched: " << total << '\n';
}

}  // namespace

void perft_command(Position& pos, std::istream& args, std::ostream& out) {
  const std::optional<int> depth = parse_depth(args);
  if (!depth) {
    // "info string" is the UCI form for free text, so a GUI does not take it for a reply.
    out << "info string error: usage: perft <depth> [fen], depth 1 to " << kMaxDepth << "\n";
    return;
  }

  const std::string fen = read_rest(args);
  if (fen.empty()) {
    write_divide(pos, *depth, out);
    return;
  }
  // A separate position, so that the current one, and the moves that led to it, are kept.
  std::optional<Position> other = Position::from_fen(fen);
  if (!other) {
    out << "info string error: perft: invalid fen\n";
    return;
  }
  write_divide(*other, *depth, out);
}

}  // namespace engine
