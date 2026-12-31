// The UCI loop: engine state, command dispatch, the reader side that answers `stop`, `quit` and
// `isready` at once, and the timer for `movetime` and clock limits (docs/decisions.md D-021).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <istream>
#include <mutex>
#include <ostream>
#include <string>
#include <string_view>

#include "board/position.hpp"
#include "eval/evaluate.hpp"
#include "search/search.hpp"
#include "search/tt.hpp"

namespace engine::uci {

// Receives one line of output, without its line end.
using LineSink = std::function<void(std::string_view)>;

// Two threads use an engine. The reader calls submit() for every input line and end_of_input() at
// the end; the main thread calls run(), which executes the commands, the search included, and
// returns after `quit`. Searching on the main thread gives the search that thread's stack (8 MiB
// on macOS and Linux), far more than 128 plies of move lists need, also in sanitizer builds;
// secondary threads get only 512 KiB on macOS.
class UciEngine {
 public:
  // `out` gets the protocol output, `err` the timing of `bench`. Each call is one whole line, made
  // under a lock, so lines from the two threads never interleave.
  UciEngine(LineSink out, LineSink err);

  // Reader side, thread safe. `stop` and `quit` take effect at once, and `isready` is answered at
  // once while a search runs; everything else is queued for run().
  void submit(std::string_view line);
  // Reader side. Same as `quit`.
  void end_of_input();

  // Main thread. Returns after `quit`, once a running search has printed its `bestmove`.
  void run();

  // For tests. Call only while run() is not executing.
  const Position& position() const { return pos_; }
  int hash_mebibytes() const { return hash_mebibytes_; }
  // What the next search evaluates with, from both options. TunedHCE chooses between the tables of
  // the HCE, so it has no effect on Material, whichever of the two options was set last.
  Evaluator evaluator() const {
    return evaluator_ == Evaluator::kHce && !tuned_hce_ ? Evaluator::kUntunedHce : evaluator_;
  }

 private:
  void write(std::string_view line);
  void execute(const std::string& line);
  void go(std::string_view args);
  void set_option(std::string_view args);
  void set_hash(int mebibytes);
  void perft(std::string_view args);
  void bench(std::string_view args);
  void finish_search();

  LineSink out_;
  LineSink err_;
  std::mutex out_mutex_;

  // Guards the queue and the counters below it; `cv_` signals a new line or a stop.
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::string> queue_;
  // `stop` must reach the search it was meant for, even if it arrives before run() has started
  // that search. Every queued `go` gets a number; a `stop` covers all numbers queued so far, and a
  // search starts with the flag already set if its number is covered.
  std::uint64_t gos_queued_ = 0;
  std::uint64_t gos_started_ = 0;
  std::uint64_t stopped_up_to_ = 0;
  bool searching_ = false;
  // Read by the search at every node; set by the reader and the timer.
  std::atomic<bool> stop_{false};

  // Touched only by the thread in run().
  Position pos_;
  TranspositionTable tt_;
  int hash_mebibytes_;
  Evaluator evaluator_ = Evaluator::kHce;  // the option Evaluator: kHce or kMaterial
  bool tuned_hce_ = true;                  // the option TunedHCE
};

// Reads commands from `in` on a reader thread and runs them on the calling thread until `quit` or
// the end of input. Returns the exit status, 0. The reader thread is detached and may still be
// blocked reading `in` after this returns, so `in` must live as long as the process (std::cin).
int run_uci(std::istream& in, std::ostream& out, std::ostream& err);

}  // namespace engine::uci
