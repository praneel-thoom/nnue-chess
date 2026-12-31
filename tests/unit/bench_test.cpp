// The `bench` command. The mechanics are tested at a small depth, so that the tests stay fast in
// the sanitizer build; the signature itself is defined by kBenchDepth. Only the comparison with
// play through the UCI loop runs at that depth.
#include "bench/bench.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "board/position.hpp"
#include "search/score.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "uci/uci.hpp"
#include "uci/uci_text.hpp"

namespace engine {
namespace {

constexpr int kTestDepth = 3;

std::vector<std::string> lines_of(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) lines.push_back(line);
  return lines;
}

struct BenchRun {
  std::string out;
  std::string err;
  std::uint64_t total;
};

BenchRun bench(int depth) {
  std::ostringstream out, err;
  const std::uint64_t total = run_bench(depth, out, err);
  return {out.str(), err.str(), total};
}

TEST(Bench, PositionsAreValid) {
  ASSERT_EQ(kBenchPositions.size(), 16U);
  for (const BenchPosition& entry : kBenchPositions) {
    SCOPED_TRACE(entry.setup);
    const std::optional<Position> pos = bench_position(entry);
    ASSERT_TRUE(pos.has_value());
    MoveList moves;
    pos->legal_moves(moves);
    EXPECT_FALSE(moves.empty());
  }
}

TEST(Bench, TwoRunsGiveTheSameOutput) {
  const BenchRun first = bench(kTestDepth);
  const BenchRun second = bench(kTestDepth);
  EXPECT_EQ(first.out, second.out);
  EXPECT_EQ(first.total, second.total);
}

// Each line equals a search of its own on a new table, which shows that the table is cleared
// before each position and that the default evaluation is used.
TEST(Bench, EachLineEqualsASearchOnANewTable) {
  const BenchRun run = bench(kTestDepth);
  const std::vector<std::string> lines = lines_of(run.out);
  ASSERT_EQ(lines.size(), kBenchPositions.size() + 1);
  const std::regex format(
      R"(bench (\d+)/16 depth (\d+) nodes (\d+) score ((?:cp|mate) -?\d+) bestmove (\S+) fen (.+))");
  std::uint64_t sum = 0;
  for (std::size_t i = 0; i < kBenchPositions.size(); ++i) {
    SCOPED_TRACE(lines[i]);
    std::smatch m;
    ASSERT_TRUE(std::regex_match(lines[i], m, format));
    Position pos = bench_position(kBenchPositions[i]).value();
    TranspositionTable tt(kBenchTableMebibytes);
    SearchLimits limits;
    limits.depth = kTestDepth;
    const SearchResult r = search(pos, limits, tt);
    EXPECT_EQ(m[1].str(), std::to_string(i + 1));
    EXPECT_EQ(m[2].str(), std::to_string(kTestDepth));
    EXPECT_EQ(m[3].str(), std::to_string(r.nodes));
    EXPECT_EQ(m[4].str(), uci::format_score(r.score));
    EXPECT_EQ(m[5].str(), Position::to_uci(r.best_move));
    EXPECT_EQ(m[6].str(), pos.fen());
    sum += std::stoull(m[3].str());
  }
  EXPECT_EQ(lines.back(), "Nodes searched: " + std::to_string(sum));
  EXPECT_EQ(run.total, sum);
}

// Timing is not a result and stays off standard output.
TEST(Bench, TimingGoesToTheErrorStream) {
  const BenchRun run = bench(1);
  EXPECT_EQ(run.out.find("Time"), std::string::npos);
  EXPECT_NE(run.err.find("Time: "), std::string::npos);
  EXPECT_NE(run.err.find("Nodes per second: "), std::string::npos);
}

TEST(Bench, ParseDepth) {
  EXPECT_EQ(parse_bench_depth(""), kBenchDepth);
  EXPECT_EQ(parse_bench_depth("3"), 3);
  EXPECT_EQ(parse_bench_depth(" 3 "), 3);
  EXPECT_EQ(parse_bench_depth(std::to_string(kMaxDepth)), kMaxDepth);
  for (const char* bad : {"0", "-1", "x", "3x", "128", "+3", "3 4"}) {
    EXPECT_FALSE(parse_bench_depth(bad).has_value()) << bad;
  }
}

// Runs `commands` through a UCI engine and returns the standard output lines. After each `go` the
// next command waits for its `bestmove`: end of input stops every search still running or queued,
// so submitting everything up front would test only interrupted searches.
std::vector<std::string> uci_session(const std::vector<std::string>& commands) {
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<std::string> out;
  std::size_t bestmoves = 0;
  uci::UciEngine engine(
      [&](std::string_view line) {
        std::lock_guard lock(mutex);
        out.emplace_back(line);
        if (line.rfind("bestmove ", 0) == 0) ++bestmoves;
        cv.notify_all();
      },
      [](std::string_view) {});
  std::thread runner([&engine] { engine.run(); });
  std::size_t gos = 0;
  for (const std::string& command : commands) {
    engine.submit(command);
    if (command.rfind("go", 0) != 0) continue;
    ++gos;
    std::unique_lock lock(mutex);
    // Backstop only; every search here takes far less, also under sanitizers.
    const bool done = cv.wait_for(lock, std::chrono::seconds(60), [&] { return bestmoves == gos; });
    EXPECT_TRUE(done) << "no bestmove after " << command;
  }
  engine.end_of_input();
  runner.join();
  return out;
}

// The options do not change bench, and bench does not change the game: the same position and
// table give the same next search.
TEST(Bench, IgnoresTheOptionsAndKeepsTheGameState) {
  const std::string depth = std::to_string(kTestDepth);
  const std::vector<std::string> with_bench = uci_session({
      "setoption name Hash value 1",
      "setoption name Evaluator value Material",
      "position fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
      "go depth 4",
      "bench " + depth,
      "go depth 4",
  });
  const std::vector<std::string> without_bench = uci_session({
      "setoption name Hash value 1",
      "setoption name Evaluator value Material",
      "position fen r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
      "go depth 4",
      "go depth 4",
  });

  // The bench lines in the session equal a fresh run.
  const std::vector<std::string> expected = lines_of(bench(kTestDepth).out);
  std::vector<std::string> bench_lines;
  std::vector<std::string> other;
  for (const std::string& line : with_bench) {
    if (line.rfind("bench ", 0) == 0 || line.rfind("Nodes searched: ", 0) == 0) {
      bench_lines.push_back(line);
    } else {
      other.push_back(line);
    }
  }
  EXPECT_EQ(bench_lines, expected);
  // Both searches ran to the end; otherwise the comparison below would hold trivially.
  ASSERT_EQ(
      std::count_if(other.begin(), other.end(),
                    [](const std::string& line) { return line.rfind("info depth 4 ", 0) == 0; }),
      2);
  // Everything else, the second search included, is as if bench had not run.
  std::vector<std::string> without_times;
  const std::regex timing(R"( time \d+ nps \d+)");
  for (const std::string& line : other)
    without_times.push_back(std::regex_replace(line, timing, ""));
  std::vector<std::string> reference;
  for (const std::string& line : without_bench) {
    reference.push_back(std::regex_replace(line, timing, ""));
  }
  EXPECT_EQ(without_times, reference);
}

// One "nodes N score S bestmove M" per bench position, and the sum of the nodes.
struct Played {
  std::vector<std::string> lines;
  std::uint64_t total = 0;
};

// Searches the bench positions at the depth of the signature through the UCI loop, after sending
// `options`. The output of the options themselves is not expected: none of them may print anything.
Played play_bench_positions(const std::vector<std::string>& options) {
  std::vector<std::string> commands = options;
  for (const BenchPosition& entry : kBenchPositions) {
    const std::string setup = entry.setup;
    commands.push_back("ucinewgame");
    commands.push_back("position " + (setup.rfind("startpos", 0) == 0 ? setup : "fen " + setup));
    commands.push_back("go depth " + std::to_string(kBenchDepth));
  }
  // The last info line of a search and the bestmove after it.
  const std::regex info(R"(info depth \d+ score ((?:cp|mate) -?\d+) nodes (\d+) .*)");
  Played played;
  std::string nodes = "0";
  std::string score;
  for (const std::string& line : uci_session(commands)) {
    std::smatch m;
    if (std::regex_match(line, m, info)) {
      score = m[1].str();
      nodes = m[2].str();
    } else {
      EXPECT_EQ(line.rfind("bestmove ", 0), 0U) << line;
      played.lines.push_back("nodes " + nodes + " score " + score + " " + line);
      played.total += std::stoull(nodes);
      nodes = "0";
      score.clear();
    }
  }
  return played;
}

// Matches play through the UCI loop, but `bench` does not use it, so a feature lost there would
// leave the signature as it is. Here an engine that was sent no option searches the bench positions
// at the depth of the signature, and must give the same nodes, score and move for each.
TEST(Bench, DefaultUciPlayEqualsTheBench) {
  ASSERT_EQ(uci::kHashDefaultMebibytes, kBenchTableMebibytes);
  const BenchRun run = bench(kBenchDepth);

  // Precondition: without any one feature the total differs, so its loss cannot go unnoticed.
  using Feature = bool SearchFeatures::*;
  for (const Feature feature : {&SearchFeatures::pvs, &SearchFeatures::null_move,
                                &SearchFeatures::lmr, &SearchFeatures::aspiration}) {
    std::uint64_t total = 0;
    for (const BenchPosition& entry : kBenchPositions) {
      Position pos = bench_position(entry).value();
      TranspositionTable tt(kBenchTableMebibytes);
      SearchLimits limits;
      limits.depth = kBenchDepth;
      limits.features = {.pvs = true, .null_move = true, .lmr = true, .aspiration = true};
      limits.features.*feature = false;
      total += search(pos, limits, tt).nodes;
    }
    ASSERT_NE(total, run.total);
  }

  const Played played = play_bench_positions({});

  const std::regex bench_line(R"(bench \d+/16 depth \d+ (nodes .* bestmove \S+) fen .+)");
  std::vector<std::string> expected;
  for (const std::string& line : lines_of(run.out)) {
    std::smatch m;
    if (std::regex_match(line, m, bench_line)) expected.push_back(m[1].str());
  }
  ASSERT_EQ(expected.size(), kBenchPositions.size());
  EXPECT_EQ(played.lines, expected);
  EXPECT_EQ(played.total, run.total);
}

// With TunedHCE=false the engine is the one from before the tuning, so the bench positions still
// give the total that bench/signature.txt had then. This is the base side of the match
// (docs/decisions.md D-048), and it goes with the option.
TEST(Bench, TheUntunedTablesKeepTheFormerTotal) {
  EXPECT_EQ(play_bench_positions({"setoption name TunedHCE value false"}).total, 2401069U);
}

TEST(Bench, BadDepthInTheUciLoop) {
  const std::vector<std::string> out = uci_session({"bench x", "bench 0"});
  ASSERT_EQ(out.size(), 2U);
  EXPECT_EQ(out[0].rfind("info string error", 0), 0U);
  EXPECT_EQ(out[1].rfind("info string error", 0), 0U);
}

}  // namespace
}  // namespace engine
