// The UCI loop, driven through its line interface: a feeder thread plays the GUI while run()
// executes on the test's own thread, as on the engine's main thread. Timeouts are generous
// backstops, not timing assertions, so that the tests stay stable under sanitizers and on loaded CI
// runners.
#include "uci/uci.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"
#include "uci/perft_command.hpp"
#include "uci/uci_text.hpp"

namespace engine::uci {
namespace {

using namespace std::chrono_literals;

// Long enough for a sanitizer build on a slow runner; a correct engine answers in milliseconds.
constexpr auto kBackstop = 60s;

bool starts_with(const std::string& s, std::string_view prefix) {
  return s.compare(0, prefix.size(), prefix) == 0;
}

// The value after `key` in an `info` line, or empty.
std::string field(const std::string& line, const std::string& key) {
  std::istringstream in(line);
  std::string word;
  while (in >> word) {
    if (word == key) {
      std::string value;
      in >> value;
      if (key == "score") {
        std::string number;
        in >> number;
        value += " " + number;
      }
      return value;
    }
  }
  return "";
}

class Session {
 public:
  // `bestmove_delay` holds the engine thread in the output sink after each bestmove line, as a
  // slow stdout pipe or a preemption at that point would. It widens the window between writing
  // bestmove and the engine's next statement, so that ordering races show up on every run.
  explicit Session(std::chrono::microseconds bestmove_delay = std::chrono::microseconds(0))
      : bestmove_delay_(bestmove_delay),
        engine_(
            [this](std::string_view line) {
              record(out_, line);
              if (bestmove_delay_.count() > 0 && line.substr(0, 8) == "bestmove") {
                std::this_thread::sleep_for(bestmove_delay_);
              }
            },
            [this](std::string_view line) { record(err_, line); }) {}

  // Runs `script` on a feeder thread while run() executes here. When the script returns, the
  // input ends, which stops any search and ends run(), unless the script already sent quit.
  void play(const std::function<void(Session&)>& script) {
    std::thread feeder([&] {
      script(*this);
      engine_.end_of_input();
    });
    engine_.run();
    exited_ = true;
    feeder.join();
  }

  void send(std::string_view line) { engine_.submit(line); }

  // Waits until the output has a line, at index `from` or later, that satisfies `pred`, and
  // returns its index.
  std::optional<std::size_t> wait_for(const std::function<bool(const std::string&)>& pred,
                                      std::size_t from = 0,
                                      std::chrono::milliseconds timeout = kBackstop) {
    std::unique_lock lock(mutex_);
    std::optional<std::size_t> found;
    cv_.wait_for(lock, timeout, [&] {
      for (std::size_t i = from; i < out_.size(); ++i) {
        if (pred(out_[i])) {
          found = i;
          return true;
        }
      }
      return false;
    });
    return found;
  }

  std::optional<std::size_t> wait_for_line(const std::string& exact, std::size_t from = 0,
                                           std::chrono::milliseconds timeout = kBackstop) {
    return wait_for([&](const std::string& l) { return l == exact; }, from, timeout);
  }

  std::optional<std::size_t> wait_for_prefix(const std::string& prefix, std::size_t from = 0,
                                             std::chrono::milliseconds timeout = kBackstop) {
    return wait_for([&](const std::string& l) { return starts_with(l, prefix); }, from, timeout);
  }

  // isready is queued behind earlier commands when no search runs, so its answer shows that they
  // are done. Returns the index after the readyok line.
  std::size_t sync() {
    const std::size_t from = size();
    send("isready");
    const std::optional<std::size_t> at = wait_for_line("readyok", from);
    EXPECT_TRUE(at.has_value()) << "no readyok";
    return at ? *at + 1 : size();
  }

  std::vector<std::string> out() {
    std::lock_guard lock(mutex_);
    return out_;
  }
  std::vector<std::string> err() {
    std::lock_guard lock(mutex_);
    return err_;
  }
  std::size_t size() {
    std::lock_guard lock(mutex_);
    return out_.size();
  }
  bool exited() const { return exited_; }
  UciEngine& engine() { return engine_; }

 private:
  void record(std::vector<std::string>& lines, std::string_view line) {
    {
      std::lock_guard lock(mutex_);
      lines.emplace_back(line);
    }
    cv_.notify_all();
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::string> out_;
  std::vector<std::string> err_;
  std::atomic<bool> exited_{false};
  std::chrono::microseconds bestmove_delay_;
  UciEngine engine_;
};

// Lines from `from` on that start with `prefix`.
std::vector<std::string> lines_with(const std::vector<std::string>& lines, std::string_view prefix,
                                    std::size_t from = 0) {
  std::vector<std::string> found;
  for (std::size_t i = from; i < lines.size(); ++i) {
    if (starts_with(lines[i], prefix)) found.push_back(lines[i]);
  }
  return found;
}

bool is_legal_bestmove(const std::string& line, const Position& pos) {
  if (!starts_with(line, "bestmove ")) return false;
  return pos.parse_uci(line.substr(9)).has_value();
}

Position parse(const char* fen) {
  std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.value_or(Position::startpos());
}

SearchResult direct_search(const char* fen, int depth, Evaluator evaluator,
                           std::size_t table_mebibytes = 16, SearchFeatures features = {}) {
  Position pos = parse(fen);
  TranspositionTable tt(table_mebibytes);
  SearchLimits limits;
  limits.depth = depth;
  limits.evaluator = evaluator;
  limits.features = features;
  return search(pos, limits, tt);
}

// Runs `go_line` and returns the last info line and the bestmove line of that search.
struct GoOutput {
  std::vector<std::string> infos;
  std::string bestmove;
};

GoOutput go_and_wait(Session& s, const std::string& go_line) {
  const std::size_t from = s.size();
  s.send(go_line);
  const std::optional<std::size_t> at = s.wait_for_prefix("bestmove", from);
  EXPECT_TRUE(at.has_value()) << "no bestmove after " << go_line;
  GoOutput result;
  if (!at) return result;
  const std::vector<std::string> lines = s.out();
  for (std::size_t i = from; i < *at; ++i) {
    if (starts_with(lines[i], "info depth")) result.infos.push_back(lines[i]);
  }
  result.bestmove = lines[*at];
  return result;
}

// A field of the last info line, or empty if there was none.
std::string last_field(const GoOutput& go, const std::string& key) {
  return go.infos.empty() ? std::string() : field(go.infos.back(), key);
}

constexpr const char* kStartFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr const char* kMatedInOne = "7k/R7/8/8/8/8/8/1R2K3 b - - 0 1";
constexpr const char* kLockedPawns = "8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1";

TEST(UciLoop, UciListsTheOptions) {
  Session s;
  s.play([](Session& session) {
    session.send("uci");
    EXPECT_TRUE(session.wait_for_line("uciok").has_value());
    session.sync();
  });
  const std::vector<std::string> out = s.out();
  ASSERT_GE(out.size(), 6U);
  EXPECT_EQ(out[0], "id name nnue-chess");
  EXPECT_TRUE(starts_with(out[1], "id author "));
  EXPECT_EQ(out[2], "option name Hash type spin default 16 min 1 max 1024");
  EXPECT_EQ(out[3], "option name Evaluator type combo default HCE var HCE var Material");
  EXPECT_EQ(out[4], "option name TunedHCE type check default true");
  EXPECT_EQ(out[5], "uciok");
  EXPECT_EQ(out.back(), "readyok");
}

TEST(UciLoop, PositionKeepsTheHistory) {
  Session s;
  s.play([](Session& session) {
    session.send("position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8");
    session.sync();
  });
  EXPECT_EQ(s.engine().position().fen(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 8 5");
  EXPECT_TRUE(s.engine().position().is_repetition(0));
}

TEST(UciLoop, InvalidPositionLeavesThePositionUnchanged) {
  Session s;
  s.play([](Session& session) {
    session.send("position startpos moves e2e4");
    session.sync();
    const std::size_t from = session.size();
    session.send("position startpos moves e2e4 e7e5 e1e3");
    session.send("position fen 4k3/9/8/8/8/8/8/K2R4 w - - 0 1");
    session.sync();
    const std::vector<std::string> errors = lines_with(session.out(), "info string error", from);
    ASSERT_EQ(errors.size(), 2U);
    EXPECT_NE(errors[0].find("e1e3"), std::string::npos);
    EXPECT_NE(errors[1].find("fen"), std::string::npos);
  });
  EXPECT_EQ(s.engine().position().fen(),
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
}

TEST(UciLoop, GoDepthPrintsEveryIterationThenABestMove) {
  Session s;
  GoOutput go;
  s.play([&go](Session& session) {
    session.send("position startpos");
    go = go_and_wait(session, "go depth 3");
  });
  ASSERT_EQ(go.infos.size(), 3U);
  for (int depth = 1; depth <= 3; ++depth) {
    const std::string& info = go.infos[static_cast<std::size_t>(depth - 1)];
    EXPECT_EQ(field(info, "depth"), std::to_string(depth)) << info;
    EXPECT_FALSE(field(info, "time").empty()) << info;
    EXPECT_FALSE(field(info, "nps").empty()) << info;
    EXPECT_FALSE(field(info, "pv").empty()) << info;
  }
  EXPECT_TRUE(is_legal_bestmove(go.bestmove, Position::startpos())) << go.bestmove;
  // The engine's table is new, 16 MiB, so the search equals a direct one.
  const SearchResult direct = direct_search(kStartFen, 3, Evaluator::kHce);
  EXPECT_EQ(field(go.infos.back(), "score"), format_score(direct.score));
  EXPECT_EQ(field(go.infos.back(), "nodes"), std::to_string(direct.nodes));
  EXPECT_EQ(field(go.infos.back(), "pv"), Position::to_uci(direct.best_move));
  EXPECT_EQ(go.bestmove, "bestmove " + Position::to_uci(direct.best_move));
}

TEST(UciLoop, GoNodesOneGivesALegalMove) {
  Session s;
  GoOutput go;
  s.play([&go](Session& session) {
    session.send("position startpos moves e2e4");
    go = go_and_wait(session, "go nodes 1");
  });
  EXPECT_TRUE(go.infos.empty());
  Position after = parse("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  EXPECT_TRUE(is_legal_bestmove(go.bestmove, after)) << go.bestmove;
}

// Mated in one: the search ends by itself at depth 2, long before `stop`.
TEST(UciLoop, InfiniteWaitsForStop) {
  Session s;
  s.play([](Session& session) {
    session.send(std::string("position fen ") + kMatedInOne);
    const std::size_t from = session.size();
    session.send("go infinite");
    const auto depth2 = session.wait_for(
        [](const std::string& l) { return starts_with(l, "info depth 2 "); }, from);
    ASSERT_TRUE(depth2.has_value());
    EXPECT_EQ(field(session.out()[*depth2], "score"), "mate -1");
    // isready during the search is answered at once, not queued behind it.
    const std::size_t before_ready = session.size();
    session.send("isready");
    EXPECT_TRUE(session.wait_for_line("readyok", before_ready, 10s).has_value());
    // A short wait for a bestmove that must not come.
    EXPECT_FALSE(session.wait_for_prefix("bestmove", from, 300ms).has_value());
    session.send("stop");
    const auto best = session.wait_for_prefix("bestmove", from);
    ASSERT_TRUE(best.has_value());
    EXPECT_EQ(session.out()[*best], "bestmove h8g8");
    session.sync();
    EXPECT_EQ(lines_with(session.out(), "bestmove", from).size(), 1U);
  });
}

TEST(UciLoop, BareGoIsInfinite) {
  Session s;
  s.play([](Session& session) {
    session.send(std::string("position fen ") + kMatedInOne);
    const std::size_t from = session.size();
    session.send("go");
    ASSERT_TRUE(session.wait_for_prefix("info depth 2 ", from).has_value());
    EXPECT_FALSE(session.wait_for_prefix("bestmove", from, 300ms).has_value());
    session.send("stop");
    EXPECT_TRUE(session.wait_for_line("bestmove h8g8", from).has_value());
  });
}

TEST(UciLoop, StopAtOnceGivesOneLegalMove) {
  Session s;
  s.play([](Session& session) {
    session.send("position startpos");
    const std::size_t from = session.size();
    session.send("go infinite");
    session.send("stop");
    const auto best = session.wait_for_prefix("bestmove", from);
    ASSERT_TRUE(best.has_value());
    EXPECT_TRUE(is_legal_bestmove(session.out()[*best], Position::startpos()));
    session.sync();
    EXPECT_EQ(lines_with(session.out(), "bestmove", from).size(), 1U);
  });
}

// A `stop` while idle must not stop the next search.
TEST(UciLoop, StopWhenIdleIsIgnored) {
  Session s;
  GoOutput go;
  s.play([&go](Session& session) {
    session.send("stop");
    session.sync();
    go = go_and_wait(session, "go depth 2");
  });
  EXPECT_EQ(go.infos.size(), 2U);
}

TEST(UciLoop, QuitDuringAnInfiniteSearch) {
  Session s;
  bool exited = false;
  s.play([&exited](Session& session) {
    session.send("position startpos");
    const std::size_t from = session.size();
    session.send("go infinite");
    ASSERT_TRUE(session.wait_for_prefix("info depth 1 ", from).has_value());
    session.send("quit");
    const auto best = session.wait_for_prefix("bestmove", from);
    ASSERT_TRUE(best.has_value());
    EXPECT_TRUE(is_legal_bestmove(session.out()[*best], Position::startpos()));
    // run() returns on quit alone, before the script ends the input.
    const auto deadline = std::chrono::steady_clock::now() + kBackstop;
    while (!session.exited() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    exited = session.exited();
  });
  EXPECT_TRUE(exited);
}

TEST(UciLoop, NoLegalMove) {
  Session s;
  GoOutput stalemate;
  GoOutput mate;
  s.play([&](Session& session) {
    session.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    stalemate = go_and_wait(session, "go depth 3");
    session.send("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    mate = go_and_wait(session, "go depth 3");
  });
  ASSERT_EQ(stalemate.infos.size(), 1U);
  EXPECT_EQ(field(stalemate.infos[0], "depth"), "0");
  EXPECT_EQ(field(stalemate.infos[0], "score"), "cp 0");
  EXPECT_EQ(stalemate.bestmove, "bestmove 0000");
  ASSERT_EQ(mate.infos.size(), 1U);
  EXPECT_EQ(field(mate.infos[0], "score"), "mate 0");
  EXPECT_EQ(mate.bestmove, "bestmove 0000");
}

// Infinite mode applies to a position without moves too: bestmove 0000 only after stop.
TEST(UciLoop, NoLegalMoveInInfiniteMode) {
  Session s;
  s.play([](Session& session) {
    session.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    const std::size_t from = session.size();
    session.send("go infinite");
    EXPECT_FALSE(session.wait_for_prefix("bestmove", from, 300ms).has_value());
    session.send("stop");
    EXPECT_TRUE(session.wait_for_line("bestmove 0000", from).has_value());
  });
}

// The engine's table is kept between searches and cleared by ucinewgame. Depth 8 in the locked
// pawn ending, as in SearchTable.TableSavesNodes.
TEST(UciLoop, UcinewgameClearsTheTable) {
  Session s;
  std::string first, second, third;
  s.play([&](Session& session) {
    session.send(std::string("position fen ") + kLockedPawns);
    first = last_field(go_and_wait(session, "go depth 8"), "nodes");
    second = last_field(go_and_wait(session, "go depth 8"), "nodes");
    session.send("ucinewgame");
    third = last_field(go_and_wait(session, "go depth 8"), "nodes");
  });
  EXPECT_LT(std::stoull(second), std::stoull(first));
  EXPECT_EQ(third, first);
  EXPECT_EQ(first, std::to_string(direct_search(kLockedPawns, 8, Evaluator::kHce).nodes));
}

// A position and depth where a 1 MiB table overflows and gives other node counts than 16 MiB. The
// test checks that precondition, so that it fails rather than passes vacuously if search changes.
constexpr const char* kHashFen =
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
constexpr int kHashDepth = 7;

TEST(UciLoop, HashResizesTheTable) {
  const std::uint64_t small = direct_search(kHashFen, kHashDepth, Evaluator::kHce, 1).nodes;
  const std::uint64_t large = direct_search(kHashFen, kHashDepth, Evaluator::kHce, 16).nodes;
  ASSERT_NE(small, large) << "precondition: the table size must matter here";

  Session s;
  std::vector<std::string> reports;
  std::string resized_nodes, kept_nodes;
  int size_after_one = 0;
  s.play([&](Session& session) {
    session.send("setoption name Hash value 1");
    session.send(std::string("position fen ") + kHashFen);
    const std::string go = "go depth " + std::to_string(kHashDepth);
    resized_nodes = last_field(go_and_wait(session, go), "nodes");
    session.send("setoption name Hash value 2000");
    session.send("setoption name Hash value 3");
    session.send("setoption name hash value 1");
    session.sync();
    reports = lines_with(session.out(), "info string");
    // Resizing cleared the table, so this search starts as the first one did.
    kept_nodes = last_field(go_and_wait(session, go), "nodes");
  });
  size_after_one = s.engine().hash_mebibytes();
  ASSERT_EQ(reports.size(), 4U);
  EXPECT_EQ(reports[0], "info string Hash 1 MiB");
  EXPECT_NE(reports[1].find("error"), std::string::npos);
  // 3 MiB does not fit a power of two of buckets; the table takes 2.
  EXPECT_EQ(reports[2], "info string Hash 2 MiB");
  EXPECT_EQ(reports[3], "info string Hash 1 MiB");
  EXPECT_EQ(resized_nodes, std::to_string(small));
  EXPECT_EQ(kept_nodes, std::to_string(small));
  EXPECT_EQ(size_after_one, 1);
  EXPECT_EQ(static_cast<std::size_t>(size_after_one),
            TranspositionTable::bucket_count(1) * 64 / (std::size_t{1} << 20));
}

// Guards the order of `bestmove` and the end of the search. If the engine wrote `bestmove` while
// it still counted as searching, an isready sent right after it was answered at once, ahead of a
// setoption sent before it, and sync() returned before the new Hash size was reported. Without
// help the window is a few instructions wide; the delay after bestmove widens it so that a wrong
// order fails here on every run. The rounds make it fail even if one round's feeder thread is
// descheduled for the whole delay.
TEST(UciLoop, IsreadyAfterBestmoveWaitsForEarlierCommands) {
  constexpr int kRounds = 200;
  Session s(std::chrono::milliseconds(1));
  int gos = 0;
  s.play([&](Session& session) {
    for (int round = 0; round < kRounds; ++round) {
      const std::size_t from = session.size();
      session.send("go depth 1");
      ++gos;
      ASSERT_TRUE(session.wait_for_prefix("bestmove", from).has_value()) << "round " << round;
      const int mebibytes = round % 2 == 0 ? 1 : 2;
      session.send("setoption name Hash value " + std::to_string(mebibytes));
      const std::size_t end = session.sync();
      const std::vector<std::string> all = session.out();
      const std::vector<std::string> lines(all.begin() + static_cast<std::ptrdiff_t>(from),
                                           all.begin() + static_cast<std::ptrdiff_t>(end));
      const std::vector<std::string> reports = lines_with(lines, "info string Hash");
      ASSERT_FALSE(reports.empty()) << "round " << round << ": readyok came before the Hash report";
      ASSERT_EQ(reports.back(), "info string Hash " + std::to_string(mebibytes) + " MiB")
          << "round " << round;
      ASSERT_EQ(lines_with(lines, "bestmove").size(), 1U) << "round " << round;
    }
  });
  EXPECT_EQ(gos, kRounds);
  EXPECT_EQ(lines_with(s.out(), "bestmove").size(), static_cast<std::size_t>(gos));
}

TEST(UciLoop, RejectedHashKeepsTheSize) {
  Session s;
  s.play([](Session& session) {
    session.send("setoption name Hash value 2000");
    session.send("setoption name Hash value abc");
    session.sync();
  });
  EXPECT_EQ(s.engine().hash_mebibytes(), 16);
}

TEST(UciLoop, EvaluatorOptionSelectsTheEvaluation) {
  const SearchResult hce = direct_search(kStartFen, 3, Evaluator::kHce);
  const SearchResult material = direct_search(kStartFen, 3, Evaluator::kMaterial);
  ASSERT_NE(hce.score, material.score) << "precondition: the evaluators must differ here";

  Session s;
  GoOutput material_go, hce_go;
  s.play([&](Session& session) {
    session.send("position startpos");
    session.send("setoption name Evaluator value Material");
    material_go = go_and_wait(session, "go depth 3");
    session.send("ucinewgame");
    session.send("setoption name Evaluator value HCE");
    hce_go = go_and_wait(session, "go depth 3");
  });
  EXPECT_EQ(last_field(material_go, "score"), format_score(material.score));
  EXPECT_EQ(last_field(material_go, "nodes"), std::to_string(material.nodes));
  EXPECT_EQ(last_field(hce_go, "score"), format_score(hce.score));
  EXPECT_EQ(last_field(hce_go, "nodes"), std::to_string(hce.nodes));
  EXPECT_EQ(s.engine().evaluator(), Evaluator::kHce);
}

// TunedHCE chooses the tables of the HCE, in both directions, and has no effect on Material
// whichever option was set last (docs/decisions.md D-048). If it did not reach the search, the
// match would play two equal sides.
TEST(UciLoop, TunedHceOptionSelectsTheTables) {
  const SearchResult tuned = direct_search(kStartFen, 3, Evaluator::kHce);
  const SearchResult untuned = direct_search(kStartFen, 3, Evaluator::kUntunedHce);
  const SearchResult material = direct_search(kStartFen, 3, Evaluator::kMaterial);
  ASSERT_NE(tuned.score, untuned.score) << "precondition: the tables must differ here";
  ASSERT_NE(material.score, tuned.score) << "precondition";
  ASSERT_NE(material.score, untuned.score) << "precondition";

  struct Step {
    std::vector<const char*> options;
    const SearchResult* expected;
    Evaluator evaluator;
  };
  const Step steps[] = {
      {{}, &tuned, Evaluator::kHce},
      {{"setoption name TunedHCE value false"}, &untuned, Evaluator::kUntunedHce},
      {{"setoption name TunedHCE value true"}, &tuned, Evaluator::kHce},
      // An invalid value is an error and keeps the setting.
      {{"setoption name TunedHCE value false", "setoption name TunedHCE value maybe"},
       &untuned,
       Evaluator::kUntunedHce},
      {{"setoption name Evaluator value Material"}, &material, Evaluator::kMaterial},
      {{"setoption name TunedHCE value true"}, &material, Evaluator::kMaterial},
      {{"setoption name TunedHCE value false"}, &material, Evaluator::kMaterial},
      // The setting made under Material applies once the HCE is back.
      {{"setoption name Evaluator value HCE"}, &untuned, Evaluator::kUntunedHce},
  };
  Session s;
  s.play([&](Session& session) {
    session.send("position startpos");
    int number = 0;
    for (const Step& step : steps) {
      SCOPED_TRACE("step " + std::to_string(++number));
      session.send("ucinewgame");
      for (const char* option : step.options) session.send(option);
      const GoOutput go = go_and_wait(session, "go depth 3");
      EXPECT_EQ(last_field(go, "score"), format_score(step.expected->score));
      EXPECT_EQ(last_field(go, "nodes"), std::to_string(step.expected->nodes));
      EXPECT_EQ(go.bestmove, "bestmove " + Position::to_uci(step.expected->best_move));
      // Safe while run() is active: the search is over, and no command is queued.
      EXPECT_EQ(session.engine().evaluator(), step.evaluator);
    }
  });
  EXPECT_EQ(lines_with(s.out(), "info string error").size(), 1U);
}

// The search features are no options (docs/decisions.md D-046). An engine that is told to switch
// one off reports one error and searches with all of them on, exactly as one that is told nothing.
// The expected features are written out, so that a changed default cannot hide on both sides.
TEST(UciLoop, SearchSwitchesAreUnknownAndChangeNothing) {
  constexpr SearchFeatures kAllOn = {
      .pvs = true, .null_move = true, .lmr = true, .aspiration = true};
  // Aspiration windows make no difference on the start position up to this depth.
  constexpr const char* kAspirationFen =
      "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
  using Feature = bool SearchFeatures::*;
  struct Switch {
    const char* name;
    Feature feature;
    const char* fen;
  };
  constexpr Switch kSwitches[] = {
      {"PVS", &SearchFeatures::pvs, kStartFen},
      {"NullMove", &SearchFeatures::null_move, kStartFen},
      {"LMR", &SearchFeatures::lmr, kStartFen},
      {"Aspiration", &SearchFeatures::aspiration, kAspirationFen},
  };
  for (const Switch& entry : kSwitches) {
    SCOPED_TRACE(entry.name);
    SearchFeatures one_off = kAllOn;
    one_off.*entry.feature = false;
    const SearchResult on = direct_search(entry.fen, 5, Evaluator::kHce, 16, kAllOn);
    const SearchResult off = direct_search(entry.fen, 5, Evaluator::kHce, 16, one_off);
    ASSERT_NE(off.nodes, on.nodes) << "precondition: the feature must change the tree here";

    for (const bool send_option : {false, true}) {
      SCOPED_TRACE(send_option ? "sent value false" : "sent no option");
      Session s;
      GoOutput go;
      std::vector<std::string> reply;
      s.play([&](Session& session) {
        if (send_option) {
          session.send(std::string("setoption name ") + entry.name + " value false");
        }
        session.sync();
        reply = session.out();
        session.send(std::string("position fen ") + entry.fen);
        go = go_and_wait(session, "go depth 5");
      });
      // The whole output up to the search: the error, if any, and the answer to isready.
      std::vector<std::string> expected = {"readyok"};
      if (send_option) {
        expected.insert(expected.begin(),
                        std::string("info string error: setoption: unknown option ") + entry.name);
      }
      EXPECT_EQ(reply, expected);
      EXPECT_EQ(last_field(go, "depth"), "5");
      EXPECT_EQ(last_field(go, "nodes"), std::to_string(on.nodes));
      EXPECT_EQ(last_field(go, "score"), format_score(on.score));
      EXPECT_EQ(go.bestmove, "bestmove " + Position::to_uci(on.best_move));
    }
  }
}

// The same for `go nodes`, the command of the matches: the last finished iteration and the move are
// those of a direct search with the same node limit and all features on.
TEST(UciLoop, GoNodesSearchesWithEveryFeature) {
  constexpr const char* kFen =
      "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
  constexpr std::uint64_t kNodes = 100000;
  constexpr SearchFeatures kAllOn = {
      .pvs = true, .null_move = true, .lmr = true, .aspiration = true};
  struct Outcome {
    std::uint64_t iteration_nodes = 0;
    int iteration_score = 0;
    std::string move;
  };
  const auto direct = [&](SearchFeatures features) {
    Outcome outcome;
    Position pos = parse(kFen);
    TranspositionTable tt(16);
    SearchLimits limits;
    limits.nodes = kNodes;
    limits.features = features;
    limits.on_iteration = [&outcome](const SearchResult& r) {
      outcome.iteration_nodes = r.nodes;
      outcome.iteration_score = r.score;
    };
    outcome.move = Position::to_uci(search(pos, limits, tt).best_move);
    return outcome;
  };
  const Outcome on = direct(kAllOn);
  using Feature = bool SearchFeatures::*;
  for (const Feature feature : {&SearchFeatures::pvs, &SearchFeatures::null_move,
                                &SearchFeatures::lmr, &SearchFeatures::aspiration}) {
    SearchFeatures one_off = kAllOn;
    one_off.*feature = false;
    ASSERT_NE(direct(one_off).iteration_nodes, on.iteration_nodes)
        << "precondition: each feature must change the tree here";
  }

  Session s;
  GoOutput go;
  s.play([&](Session& session) {
    session.send(std::string("position fen ") + kFen);
    go = go_and_wait(session, "go nodes " + std::to_string(kNodes));
  });
  EXPECT_EQ(last_field(go, "nodes"), std::to_string(on.iteration_nodes));
  EXPECT_EQ(last_field(go, "score"), format_score(on.iteration_score));
  EXPECT_EQ(go.bestmove, "bestmove " + on.move);
}

TEST(UciLoop, UnknownOptionIsAnError) {
  Session s;
  s.play([](Session& session) {
    session.send("setoption name Ponder value true");
    const std::size_t end = session.sync();
    EXPECT_EQ(lines_with(session.out(), "info string error").size(), 1U);
    EXPECT_EQ(end, 2U);
  });
}

// perft counts from the position set by `position`.
TEST(UciLoop, PerftUsesThePosition) {
  constexpr const char* kAfterE4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
  Position pos = Position::startpos();
  std::istringstream args(std::string("2 ") + kAfterE4);
  std::ostringstream expected;
  perft_command(pos, args, expected);

  Session s;
  std::vector<std::string> got;
  s.play([&got](Session& session) {
    session.send("position startpos moves e2e4");
    const std::size_t from = session.sync();
    session.send("perft 2");
    const std::size_t end = session.sync() - 1;
    const std::vector<std::string> out = session.out();
    got.assign(out.begin() + static_cast<std::ptrdiff_t>(from),
               out.begin() + static_cast<std::ptrdiff_t>(end));
  });
  std::string joined;
  for (const std::string& line : got) joined += line + "\n";
  EXPECT_EQ(joined, expected.str());
}

// The output of `go_line`, ending before the output of a `perft 1` sent right behind it. perft is
// queued and runs only after the go has returned, so the go's output is complete once perft's
// `Nodes searched:` line appears. A missing bestmove then fails the test at once instead of after
// kBackstop. Not isready: an isready queued behind a `go` is answered as soon as the go starts.
std::vector<std::string> output_of_go(Session& s, const std::string& go_line) {
  const std::size_t from = s.size();
  s.send(go_line);
  s.send("perft 1");
  const std::optional<std::size_t> mark = s.wait_for_prefix("Nodes searched:", from);
  EXPECT_TRUE(mark.has_value()) << "no perft output after " << go_line;
  const std::vector<std::string> lines = s.out();
  std::vector<std::string> go;
  for (std::size_t i = from; i < mark.value_or(lines.size()); ++i) {
    // perft prints one "<move>: <count>" line per move and a blank line before its total.
    if (lines[i].empty() || lines[i].find(": ") == 4 || lines[i].find(": ") == 5) continue;
    go.push_back(lines[i]);
  }
  return go;
}

// UCI: "for every go command a bestmove command is needed". An invalid go writes its error, then
// bestmove 0000 at once, with no search, also with `infinite` (D-027).
TEST(UciLoop, InvalidGoWritesOneBestmove) {
  const std::vector<std::string> invalid = {"go depth x",
                                            "go nodes 12a",
                                            "go movetime 1.5",
                                            "go depth +3",
                                            "go depth 99999999999999999999",
                                            "go depth",
                                            "go wtime",
                                            "go foo depth x",
                                            "go infinite depth x"};
  for (const std::string& line : invalid) {
    SCOPED_TRACE(line);
    Session s;
    std::vector<std::string> go;
    s.play([&](Session& session) {
      session.send("position startpos");
      go = output_of_go(session, line);
    });
    // The parse error returns before ignored tokens are reported, so `go foo depth x` writes no
    // "info string ignored" line.
    EXPECT_EQ(s.engine().position().fen(), Position::startpos().fen());
    // EXPECT and continue rather than ASSERT, so that every failing line is reported.
    EXPECT_EQ(go.size(), 2U);
    if (go.size() != 2) continue;
    EXPECT_TRUE(starts_with(go[0], "info string error: go: "));
    EXPECT_EQ(go[1], "bestmove 0000");
  }
}

TEST(UciLoop, InvalidGoWithNoLegalMove) {
  Session s;
  std::vector<std::string> go;
  s.play([&go](Session& session) {
    session.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    go = output_of_go(session, "go depth x");
  });
  ASSERT_EQ(go.size(), 2U);
  EXPECT_TRUE(starts_with(go[0], "info string error: go: "));
  EXPECT_EQ(go[1], "bestmove 0000");
  // Not the start position, so a reset of the position in the error path shows.
  EXPECT_EQ(s.engine().position().fen(), "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
}

// The ordering of IsreadyAfterBestmoveWaitsForEarlierCommands for the error path: bestmove 0000
// is written only once the go counts as over, so an isready sent after it, behind a setoption, is
// answered after the setoption ran. Fewer rounds, since nothing is searched.
TEST(UciLoop, IsreadyAfterInvalidGoWaitsForEarlierCommands) {
  constexpr int kRounds = 50;
  Session s(std::chrono::milliseconds(1));
  s.play([&](Session& session) {
    for (int round = 0; round < kRounds; ++round) {
      const std::size_t from = session.size();
      session.send("go depth x");
      ASSERT_TRUE(session.wait_for_prefix("bestmove", from).has_value()) << "round " << round;
      const int mebibytes = round % 2 == 0 ? 1 : 2;
      session.send("setoption name Hash value " + std::to_string(mebibytes));
      const std::size_t end = session.sync();
      const std::vector<std::string> all = session.out();
      const std::vector<std::string> lines(all.begin() + static_cast<std::ptrdiff_t>(from),
                                           all.begin() + static_cast<std::ptrdiff_t>(end));
      const std::vector<std::string> reports = lines_with(lines, "info string Hash");
      ASSERT_FALSE(reports.empty()) << "round " << round << ": readyok came before the Hash report";
      ASSERT_EQ(reports.back(), "info string Hash " + std::to_string(mebibytes) + " MiB")
          << "round " << round;
      ASSERT_EQ(lines_with(lines, "bestmove 0000").size(), 1U) << "round " << round;
    }
  });
  EXPECT_EQ(lines_with(s.out(), "bestmove 0000").size(), static_cast<std::size_t>(kRounds));
}

// A `go` sent during a search is queued and run after it, and still gets its own bestmove.
TEST(UciLoop, InvalidGoQueuedBehindASearch) {
  Session s;
  std::vector<std::string> go;
  s.play([&go](Session& session) {
    session.send("position startpos");
    const std::size_t from = session.size();
    session.send("go infinite");
    session.send("go depth x");
    session.send("perft 1");
    session.send("stop");
    const std::optional<std::size_t> mark = session.wait_for_prefix("Nodes searched:", from);
    ASSERT_TRUE(mark.has_value());
    const std::vector<std::string> lines = session.out();
    for (std::size_t i = from; i < *mark; ++i) {
      if (starts_with(lines[i], "bestmove") || starts_with(lines[i], "info string")) {
        go.push_back(lines[i]);
      }
    }
  });
  ASSERT_EQ(go.size(), 3U);
  EXPECT_TRUE(is_legal_bestmove(go[0], Position::startpos())) << go[0];
  EXPECT_TRUE(starts_with(go[1], "info string error: go: "));
  EXPECT_EQ(go[2], "bestmove 0000");
}

// Pins the queue rule for a valid go: the `stop` covers both searches, and each writes one legal
// bestmove.
TEST(UciLoop, GoQueuedBehindASearch) {
  Session s;
  std::vector<std::string> best;
  s.play([&best](Session& session) {
    session.send("position startpos");
    const std::size_t from = session.size();
    session.send("go infinite");
    session.send("go depth 1");
    session.send("perft 1");
    session.send("stop");
    const std::optional<std::size_t> mark = session.wait_for_prefix("Nodes searched:", from);
    ASSERT_TRUE(mark.has_value());
    std::vector<std::string> lines = session.out();
    lines.resize(*mark);
    best = lines_with(lines, "bestmove", from);
  });
  ASSERT_EQ(best.size(), 2U);
  EXPECT_TRUE(is_legal_bestmove(best[0], Position::startpos())) << best[0];
  EXPECT_TRUE(is_legal_bestmove(best[1], Position::startpos())) << best[1];
}

// An info line without its time and nps fields, which depend on the clock.
std::string without_timing(const std::string& line) {
  std::istringstream in(line);
  std::string word;
  std::string out;
  while (in >> word) {
    if (word == "time" || word == "nps") {
      in >> word;
      continue;
    }
    out += (out.empty() ? "" : " ") + word;
  }
  return out;
}

// The error path touches neither the table nor the position. A first search fills the table, so a
// cleared table would change the second search; the position is not sent again, so a reset would
// change it too.
TEST(UciLoop, InvalidGoLeavesTheNextSearchUnchanged) {
  const auto lines_of = [](const GoOutput& go) {
    std::vector<std::string> lines;
    for (const std::string& info : go.infos) lines.push_back(without_timing(info));
    lines.push_back(go.bestmove);
    return lines;
  };
  // The second `go depth 5` of a session, with or without an invalid go between the two, or the
  // only one on an empty table.
  const auto run = [&lines_of](bool warm, bool invalid_between) {
    Session s;
    GoOutput go;
    s.play([&](Session& session) {
      session.send("position startpos moves e2e4");
      if (warm) go_and_wait(session, "go depth 5");
      if (invalid_between) output_of_go(session, "go depth x");
      go = go_and_wait(session, "go depth 5");
    });
    return lines_of(go);
  };
  const std::vector<std::string> warm = run(true, false);
  ASSERT_EQ(warm.size(), 6U);
  // The test needs the table to matter: a warm table searches differently from an empty one.
  ASSERT_NE(warm, run(false, false));
  EXPECT_EQ(run(true, true), warm);
}

TEST(UciLoop, IgnoredGoTokensAreReported) {
  for (const char* line : {"go ponder depth 1", "go depth 1 foo"}) {
    SCOPED_TRACE(line);
    Session s;
    GoOutput go;
    s.play([&](Session& session) { go = go_and_wait(session, line); });
    EXPECT_EQ(go.infos.size(), 1U);
    EXPECT_EQ(lines_with(s.out(), "info string ignored").size(), 1U);
    EXPECT_EQ(lines_with(s.out(), "bestmove").size(), 1U);
  }
}

// A search that ends before its deadline cancels the timer: bestmove follows the depth limit, not
// the ten minute movetime. Without the cancellation the timer thread's join would wait it out.
TEST(UciLoop, TimerIsCancelledWhenTheSearchEndsFirst) {
  Session s;
  s.play([](Session& session) {
    session.send("position startpos");
    const std::size_t from = session.size();
    session.send("go depth 1 movetime 600000");
    EXPECT_TRUE(session.wait_for_prefix("bestmove", from, 10s).has_value())
        << "no bestmove within 10 s";
  });
}

TEST(UciLoop, MovetimeReturns) {
  Session s;
  GoOutput go;
  s.play([&go](Session& session) {
    session.send("position startpos");
    go = go_and_wait(session, "go movetime 50");
  });
  EXPECT_TRUE(is_legal_bestmove(go.bestmove, Position::startpos())) << go.bestmove;
}

TEST(UciLoop, ClockReturns) {
  Session s;
  GoOutput go;
  s.play([&go](Session& session) {
    session.send("position startpos moves e2e4");
    go = go_and_wait(session, "go wtime 100 btime 300 winc 0 binc 0");
  });
  Position after = parse("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  EXPECT_TRUE(is_legal_bestmove(go.bestmove, after)) << go.bestmove;
}

// Local only, like task 06's timing slice: a tight bound depends on the machine's load.
TEST(UciLoop, DISABLED_MovetimeIsKept) {
  Session s;
  std::chrono::milliseconds elapsed{};
  s.play([&elapsed](Session& session) {
    session.send("position startpos");
    session.sync();
    const auto start = std::chrono::steady_clock::now();
    go_and_wait(session, "go movetime 100");
    elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
  });
  EXPECT_GE(elapsed.count(), 100);
  EXPECT_LT(elapsed.count(), 150);
}

}  // namespace
}  // namespace engine::uci
