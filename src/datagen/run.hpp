// A data generation run (`engine datagen`): worker threads play games, a reorder buffer hands them
// to one writer in index order, and the run can be stopped and resumed without changing a byte of
// its output (D-030).
//
// Run directory: run.json (seed, every parameter that affects the output, and the build), the
// shards and journal (writer.hpp), and log.txt (progress lines with wall-clock times, so a gap from
// sleep shows).
//
// Stopping: one shared stop flag, written only by the signal path (install_stop_signals) and read
// by workers before they take the next game index, never during a game. It is not given to the
// search as SearchLimits::stop: an interrupted search would change the label of its move, so the
// output would depend on when the signal came. After a stop, games already started finish and are
// written, the journal is written, and the run returns; a resume continues with the next game.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "datagen/game.hpp"
#include "datagen/writer.hpp"

namespace engine::datagen {

// The build that runs the data generation, as the BUILD_INFO file of the build directory states it
// (one "key: value" line per field). Recorded in run.json, and a resume whose build info differs is
// refused. The engine does not hash its own binary (no SHA-256 code in C++ before the net loader
// needs one, INV-T2): the driver that runs it checks that the binary matches BUILD_INFO.
struct BuildInfo {
  std::string commit;
  std::string configure;
  std::string compiler;
  std::string compiler_version;
  std::string binary_sha256;
};

// nullopt unless every field is present and non-empty. Other keys are ignored.
std::optional<BuildInfo> parse_build_info(std::string_view text);

struct RunOptions {
  std::filesystem::path dir;
  std::uint64_t seed = 0;
  // The run plays games 0 to games - 1.
  std::uint64_t games = 0;
  // Worker threads. Not recorded in run.json: the output does not depend on it.
  int threads = 1;
  GameSettings game{};
  // Transposition table size of each worker, in MiB as the UCI option Hash takes it.
  std::size_t hash_mb = 0;
  // A shard rolls over before the next game with records once it holds this many (D-006: 10M).
  std::uint64_t shard_records = 0;
  // Checkpoint after this many games or seconds, whichever comes first.
  std::uint64_t journal_games = 0;
  std::uint64_t journal_seconds = 0;
  // The run stops gracefully when free space falls below this, checked at the start and before
  // each new shard.
  std::uint64_t disk_floor_mb = 0;
  BuildInfo build;
  // Continue the run in `dir` instead of starting a new one.
  bool resume = false;
  // A worker takes a new game only while it is fewer than window_per_thread * threads games ahead
  // of the writer, so one long game holds back a bounded number of finished games in the reorder
  // buffer. A game's records take a few KiB, so a wide window costs little memory and keeps the
  // other workers busy behind a long game. Not recorded in run.json: it does not change the output.
  // After a stop at most this many games beyond those written have been started.
  std::uint64_t window_per_thread = 16;

  // For tests. Called on the writer thread after each game is written, with the number of games
  // written in this call of run_datagen.
  std::function<void(std::uint64_t)> on_game_written;
  // For tests. Called on a worker thread right after it takes game `index`, before playing it.
  std::function<void(std::uint64_t)> on_game_started;
  // For tests: free bytes on the run's volume. Defaults to std::filesystem::space.
  std::function<std::uint64_t()> free_bytes;
  FaultHook fault;
};

// Text of run.json for these options: one "key": value line per field, so that a resume can name
// the first line that differs. Depends only on fields that affect the output, the build, and the
// table size.
std::string run_json(const RunOptions& options);

// Parses the arguments after `datagen`. Returns the options or a message for the user. Reads the
// file named by --build-info.
std::variant<RunOptions, std::string> parse_datagen_args(const std::vector<std::string>& args);

// The usage text of `engine datagen`.
std::string datagen_usage();

enum class RunStatus : std::uint8_t {
  // Every game of the run is written.
  kComplete,
  // Stopped by the stop flag or the disk floor; resume to continue.
  kStopped,
  // Nothing was written: bad options, a run directory that exists or does not match, too little
  // disk space.
  kRefused,
  // An I/O error or a broken invariant. Output after the last checkpoint is lost; resume replays
  // it.
  kError,
};

struct RunOutcome {
  RunStatus status;
  std::string message;
  // The state as of the last checkpoint, if the run got that far.
  std::optional<JournalState> journal;
};

// Runs or resumes the run described by `options`. Progress lines go to `log` and log.txt. `stop`
// is the shared stop flag; this function only reads it.
RunOutcome run_datagen(const RunOptions& options, const std::atomic<bool>& stop, std::ostream& log);

// Installs SIGINT and SIGTERM handlers: the first signal sets `stop`, a second exits at once with
// status 130. `stop` must outlive the process's use of the handlers. The handler does nothing else,
// so it stays async-signal-safe (a lock-free atomic store and _exit).
void install_stop_signals(std::atomic<bool>& stop);

}  // namespace engine::datagen
