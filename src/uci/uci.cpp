#include "uci/uci.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "bench/bench.hpp"
#include "search/score.hpp"
#include "search/search.hpp"
#include "uci/perft_command.hpp"
#include "uci/uci_text.hpp"

namespace engine::uci {
namespace {

using Clock = std::chrono::steady_clock;

std::string first_word(std::string_view line) {
  const std::vector<std::string> words = split_words(line);
  return words.empty() ? std::string() : words[0];
}

// The line after its first word.
std::string_view rest_of(std::string_view line) {
  std::size_t i = 0;
  while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])) != 0) ++i;
  while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])) == 0) ++i;
  return line.substr(i);
}

// What `info string Hash` reports: the size that TranspositionTable::resize allocates, the largest
// power of two of 64-byte buckets that fits the request.
int allocated_mebibytes(int requested) {
  return static_cast<int>(TranspositionTable::bucket_count(static_cast<std::size_t>(requested)) *
                          64 / (std::size_t{1} << 20));
}

// Sets the stop flag at a deadline, unless the search ends first. A separate thread, so that the
// search never reads the clock and fixed-depth and fixed-node searches stay deterministic.
class Timer {
 public:
  Timer(std::int64_t ms, std::function<void()> on_expiry)
      : thread_([this, ms, fire = std::move(on_expiry)] {
          const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(ms);
          bool expired = false;
          {
            std::unique_lock lock(mutex_);
            expired = !cv_.wait_until(lock, deadline, [this] { return cancelled_; });
          }
          // Outside the timer's lock: the callback takes the engine's lock, and cancel() is
          // called without it, so the two locks are never held in opposite orders.
          if (expired) fire();
        }) {}

  ~Timer() {
    {
      std::lock_guard lock(mutex_);
      cancelled_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }

  Timer(const Timer&) = delete;
  Timer& operator=(const Timer&) = delete;

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool cancelled_ = false;
  // Last, so that it starts after the members it uses are constructed.
  std::thread thread_;
};

}  // namespace

UciEngine::UciEngine(LineSink out, LineSink err)
    : out_(std::move(out)),
      err_(std::move(err)),
      pos_(Position::startpos()),
      tt_(static_cast<std::size_t>(kHashDefaultMebibytes)),
      hash_mebibytes_(allocated_mebibytes(kHashDefaultMebibytes)) {}

void UciEngine::write(std::string_view line) {
  std::lock_guard lock(out_mutex_);
  out_(line);
}

void UciEngine::submit(std::string_view line) {
  const std::string command = first_word(line);
  std::lock_guard lock(mutex_);
  if (command == "stop" || command == "quit") {
    // Covers the running search and any `go` still queued. A `stop` while idle covers only
    // searches that are already over, so the next `go` is not affected.
    stopped_up_to_ = gos_queued_;
    stop_.store(true, std::memory_order_relaxed);
    if (command == "quit") queue_.emplace_back("quit");
    cv_.notify_all();
    return;
  }
  // UCI requires an answer during a search. When idle, the answer waits in the queue, so that it
  // confirms that earlier commands, such as a new Hash size, are done.
  if (command == "isready" && searching_) {
    write("readyok");
    return;
  }
  if (command == "go") ++gos_queued_;
  queue_.emplace_back(line);
  cv_.notify_all();
}

void UciEngine::end_of_input() {
  submit("quit");
}

void UciEngine::run() {
  for (;;) {
    std::string line;
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this] { return !queue_.empty(); });
      line = std::move(queue_.front());
      queue_.pop_front();
      if (first_word(line) == "go") {
        // In the same critical section as the pop: from here on the reader answers isready at
        // once. An isready that was queued right behind this `go` would otherwise wait for the
        // whole search, which in infinite mode lasts until `stop`.
        ++gos_started_;
        stop_.store(stopped_up_to_ >= gos_started_, std::memory_order_relaxed);
        searching_ = true;
        while (!queue_.empty() && first_word(queue_.front()) == "isready") {
          queue_.pop_front();
          write("readyok");
        }
      }
    }
    if (first_word(line) == "quit") return;
    execute(line);
  }
}

void UciEngine::execute(const std::string& line) {
  const std::string command = first_word(line);
  const std::string_view args = rest_of(line);
  if (command == "uci") {
    write("id name nnue-chess");
    write("id author Praneel Thoom");
    for (const std::string& option : option_lines()) write(option);
    write("uciok");
  } else if (command == "isready") {
    write("readyok");
  } else if (command == "ucinewgame") {
    // The table is the only state kept between searches (D-018).
    tt_.clear();
  } else if (command == "position") {
    std::variant<Position, ParseError> parsed = parse_position(args);
    if (auto* error = std::get_if<ParseError>(&parsed)) {
      write("info string error: " + error->message);
    } else {
      pos_ = std::get<Position>(std::move(parsed));
    }
  } else if (command == "go") {
    go(args);
  } else if (command == "setoption") {
    set_option(args);
  } else if (command == "perft") {
    perft(args);
  } else if (command == "bench") {
    bench(args);
  }
  // Anything else, including debug, register, ponderhit and empty lines, is ignored.
}

void UciEngine::finish_search() {
  std::lock_guard lock(mutex_);
  searching_ = false;
}

void UciEngine::go(std::string_view args) {
  const Clock::time_point start = Clock::now();
  const std::variant<GoParams, ParseError> parsed = parse_go(args);
  if (const auto* error = std::get_if<ParseError>(&parsed)) {
    write("info string error: " + error->message);
    // UCI needs a bestmove for every go, or a GUI waiting for it hangs. The limits are unknown, so
    // nothing is searched and 0000 says so; it is written at once, also with `infinite`, since no
    // search runs that a `stop` could end (D-027). finish_search() comes first for the ordering
    // reason given before the bestmove at the end of this function.
    finish_search();
    write("bestmove 0000");
    return;
  }
  const GoParams& params = std::get<GoParams>(parsed);
  for (const std::string& token : params.ignored) write("info string ignored: " + token);

  GoPlan plan = plan_go(params, pos_.side_to_move(), evaluator_);
  plan.limits.features = features_;
  plan.limits.stop = &stop_;
  plan.limits.on_iteration = [this, start](const SearchResult& r) {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
    const std::uint64_t time = static_cast<std::uint64_t>(ms.count());
    write("info depth " + std::to_string(r.depth) + " score " + format_score(r.score) + " nodes " +
          std::to_string(r.nodes) + " time " + std::to_string(time) + " nps " +
          std::to_string(r.nodes * 1000 / std::max<std::uint64_t>(time, 1)) + " pv " +
          Position::to_uci(r.best_move));
  };

  const auto set_stop = [this] {
    std::lock_guard lock(mutex_);
    stop_.store(true, std::memory_order_relaxed);
    cv_.notify_all();
  };
  std::optional<Timer> timer;
  if (plan.deadline_ms) timer.emplace(*plan.deadline_ms, set_stop);

  const SearchResult result = search(pos_, plan.limits, tt_);
  if (result.best_move == Move(Move::NO_MOVE)) {
    // No legal move: the search returned the score of mate or stalemate without an iteration.
    write("info depth 0 score " + format_score(result.score));
  }

  if (plan.infinite) {
    // UCI: in infinite mode `bestmove` follows `stop` only, also when the search ended by itself
    // (a mate found, the maximum depth, or no legal move).
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [this] { return stop_.load(std::memory_order_relaxed); });
  }
  timer.reset();

  // The search ends before `bestmove` is written, not after. A client that has seen `bestmove`
  // and then sends setoption and isready must get readyok only after the setoption ran. If
  // searching_ were still true here, submit() would answer that isready at once (D-021).
  finish_search();
  write("bestmove " + (result.best_move == Move(Move::NO_MOVE)
                           ? std::string("0000")
                           : Position::to_uci(result.best_move)));
}

void UciEngine::set_option(std::string_view args) {
  const OptionValue value = parse_setoption(args);
  if (const auto* error = std::get_if<ParseError>(&value)) {
    write("info string error: " + error->message);
  } else if (const auto* hash = std::get_if<HashOption>(&value)) {
    set_hash(hash->mebibytes);
  } else if (const auto* pvs = std::get_if<PvsOption>(&value)) {
    features_.pvs = pvs->on;
  } else if (const auto* null_move = std::get_if<NullMoveOption>(&value)) {
    features_.null_move = null_move->on;
  } else if (const auto* lmr = std::get_if<LmrOption>(&value)) {
    features_.lmr = lmr->on;
  } else if (const auto* aspiration = std::get_if<AspirationOption>(&value)) {
    features_.aspiration = aspiration->on;
  } else {
    evaluator_ = std::get<EvaluatorOption>(value).evaluator;
  }
}

// resize() frees the old table before it allocates the new one, so after a failed allocation the
// table is off. The previous size is then restored, which needs no more memory than before.
void UciEngine::set_hash(int mebibytes) {
  try {
    tt_.resize(static_cast<std::size_t>(mebibytes));
    hash_mebibytes_ = allocated_mebibytes(mebibytes);
  } catch (const std::bad_alloc&) {
    write("info string error: cannot allocate " + std::to_string(mebibytes) + " MiB");
    try {
      tt_.resize(static_cast<std::size_t>(hash_mebibytes_));
    } catch (const std::bad_alloc&) {
      tt_.resize(0);
      hash_mebibytes_ = 0;
      write("info string error: the table is off");
    }
  }
  write("info string Hash " + std::to_string(hash_mebibytes_) + " MiB");
}

void UciEngine::perft(std::string_view args) {
  std::istringstream in{std::string(args)};
  std::ostringstream out;
  perft_command(pos_, in, out);
  std::istringstream lines(out.str());
  std::string line;
  while (std::getline(lines, line)) write(line);
}

// Uses neither the engine's position nor its table nor the options, so that the total is the
// signature whatever was set before.
void UciEngine::bench(std::string_view args) {
  const std::optional<int> depth = parse_bench_depth(args);
  if (!depth) {
    write("info string error: usage: bench [depth], depth 1 to " + std::to_string(kMaxDepth));
    return;
  }
  std::ostringstream out;
  std::ostringstream err;
  run_bench(*depth, out, err);
  std::lock_guard lock(out_mutex_);
  for (const auto& [text, sink] : {std::pair{out.str(), &out_}, std::pair{err.str(), &err_}}) {
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) (*sink)(line);
  }
}

int run_uci(std::istream& in, std::ostream& out, std::ostream& err) {
  // Shared with the reader thread, which is detached: after `quit` it may still be blocked reading
  // input that never comes, and joining it would hang. The engine must then outlive this function.
  auto engine = std::make_shared<UciEngine>(
      [&out](std::string_view line) {
        // A GUI reads through a pipe, which is not flushed at line ends.
        out << line << '\n' << std::flush;
      },
      [&err](std::string_view line) { err << line << '\n'
                                          << std::flush; });
  std::thread reader([engine, &in] {
    std::string line;
    while (std::getline(in, line)) engine->submit(line);
    engine->end_of_input();
  });
  reader.detach();
  engine->run();
  return 0;
}

}  // namespace engine::uci
