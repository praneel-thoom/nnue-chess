#include "bench/bench.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <string>
#include <system_error>
#include <vector>

#include "search/score.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "uci/uci_text.hpp"

namespace engine {

// Chosen for this project; none is taken from another engine's bench list.
const std::array<BenchPosition, 16> kBenchPositions = {{
    // The six positions of the Chess Programming Wiki perft page (D-014): castling, en passant
    // and promotions in many forms.
    {"startpos"},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"},
    // Openings 1, 3, 5, 7, 11 and 13 of the self-play check (tests/support/selfplay.hpp). Written
    // as moves, so that the game history is part of the position.
    {"startpos moves e2e4 e7e5 g1f3 b8c6"},
    {"startpos moves e2e4 e7e6 d2d4 d7d5"},
    {"startpos moves d2d4 d7d5 c2c4 e7e6"},
    {"startpos moves d2d4 g8f6 c2c4 e7e6"},
    {"startpos moves e2e4 d7d5 e4d5 d8d5"},
    {"startpos moves e2e4 e7e5 f1c4 g8f6"},
    // From the search tests: a locked pawn ending where the table saves most nodes, a rook
    // ending, a mate in two (keeps mate scores and their table conversion in the signature), and
    // the four knights position of SearchTable.AFailLowStoresNoMove.
    {"8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1"},
    {"4k3/8/8/8/8/8/8/K2R4 w - - 0 1"},
    {"7k/8/8/8/8/8/R7/1R2K3 w - - 0 1"},
    {"r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"},
}};

std::optional<Position> bench_position(const BenchPosition& entry) {
  const std::string setup = entry.setup;
  // parse_position takes "startpos ..." as it is and a bare FEN after the word "fen".
  const std::string args = setup.rfind("startpos", 0) == 0 ? setup : "fen " + setup;
  auto parsed = uci::parse_position(args);
  if (!std::holds_alternative<Position>(parsed)) return std::nullopt;
  return std::get<Position>(std::move(parsed));
}

std::uint64_t run_bench(int depth, std::ostream& out, std::ostream& err) {
  const auto start = std::chrono::steady_clock::now();
  // Its own table: `bench` must give the same total whatever the Hash option says.
  TranspositionTable tt(static_cast<std::size_t>(kBenchTableMebibytes));
  std::uint64_t total = 0;
  const std::size_t count = kBenchPositions.size();
  for (std::size_t i = 0; i < count; ++i) {
    Position pos = bench_position(kBenchPositions[i]).value();
    // Cleared before each position, so that every line can be reproduced on its own with
    // ucinewgame, position and go depth, and a difference between platforms points to one line.
    tt.clear();
    SearchLimits limits;
    limits.depth = depth;  // the default evaluation, no node limit, no stop flag, no callback
    const SearchResult r = search(pos, limits, tt);
    total += r.nodes;
    out << "bench " << i + 1 << "/" << count << " depth " << depth << " nodes " << r.nodes
        << " score " << uci::format_score(r.score) << " bestmove " << Position::to_uci(r.best_move)
        << " fen " << pos.fen() << '\n';
  }
  out << "Nodes searched: " << total << '\n';

  // Timing is not a result (spec Section 1.4) and differs between runs, so it stays off the
  // output that is compared.
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
  const std::uint64_t elapsed = static_cast<std::uint64_t>(std::max<std::int64_t>(ms, 1));
  err << "Time: " << ms << " ms\n"
      << "Nodes per second: " << total * 1000 / elapsed << '\n';
  return total;
}

std::optional<int> parse_bench_depth(std::string_view text) {
  const std::vector<std::string> words = uci::split_words(text);
  if (words.empty()) return kBenchDepth;
  if (words.size() != 1) return std::nullopt;
  int depth = 0;
  const std::string& word = words[0];
  const char* const end = word.data() + word.size();
  // from_chars rejects "+3" and reports trailing text such as "3x".
  const auto [stop, error] = std::from_chars(word.data(), end, depth);
  if (error != std::errc{} || stop != end || depth < 1 || depth > kMaxDepth) return std::nullopt;
  return depth;
}

}  // namespace engine
