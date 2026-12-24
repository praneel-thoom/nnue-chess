#include "datagen/run.hpp"

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "search/tt.hpp"

namespace engine::datagen {
namespace {

namespace fs = std::filesystem;

constexpr int kMaxThreads = 256;
// Keeps disk_floor_mb * 2^20 within 64 bits.
constexpr std::uint64_t kMaxDiskFloorMb = std::uint64_t{1} << 40;
// Keeps the interval far inside std::chrono::seconds and the nanosecond durations of steady_clock,
// whose signed 64-bit counts would overflow for values near 2^63 ns (about 292 years).
constexpr std::uint64_t kMaxJournalSeconds = 1000000;
// Workers and the writer wake at least this often to look at the stop flag, which a signal sets
// without notifying anyone.
constexpr auto kPoll = std::chrono::milliseconds(50);

std::string json_string(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      // Through unsigned char, so the value is known to be below 256 and four hex digits fit.
      char escaped[16];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x",
                    static_cast<unsigned>(static_cast<unsigned char>(c)));
      out += escaped;
    } else {
      out += c;
    }
  }
  return out + "\"";
}

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  // Through rdbuf, not std::string(istreambuf_iterator, ...): GCC 13 at -O3 reports a false
  // -Wnull-dereference inside libstdc++ for the iterator constructor.
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

std::vector<std::string> lines_of(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  return lines;
}

// The first line where the stored run file and the one for the given options differ.
std::string run_json_difference(const std::string& stored, const std::string& expected) {
  const std::vector<std::string> a = lines_of(stored);
  const std::vector<std::string> b = lines_of(expected);
  for (std::size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
    const std::string left = i < a.size() ? a[i] : "(no line)";
    const std::string right = i < b.size() ? b[i] : "(no line)";
    if (left != right) {
      return "run.json line " + std::to_string(i + 1) + " is " + left + " but these options give " +
             right;
    }
  }
  return "run.json differs from these options";
}

std::optional<std::string> check_options(const RunOptions& o) {
  if (o.dir.empty()) return "no run directory";
  if (o.games == 0) return "games must be at least 1";
  if (o.threads < 1 || o.threads > kMaxThreads) {
    return "threads must be from 1 to " + std::to_string(kMaxThreads);
  }
  if (!o.game.valid()) {
    return "invalid game settings (nodes and depth at least 1, depth at most " +
           std::to_string(kMaxDepth) + ", max fullmove 1 to " + std::to_string(kMaxFullmoveCap) +
           ", min ply at least random plies, a positive win score when win plies is set)";
  }
  if (o.hash_mb < 1 || o.hash_mb > TranspositionTable::kMaxMebibytes) {
    return "hash must be from 1 to " + std::to_string(TranspositionTable::kMaxMebibytes) + " MiB";
  }
  if (o.shard_records == 0) return "shard records must be at least 1";
  if (o.journal_games == 0 || o.journal_seconds == 0 || o.journal_seconds > kMaxJournalSeconds) {
    return "journal games must be at least 1, journal seconds from 1 to " +
           std::to_string(kMaxJournalSeconds);
  }
  if (o.disk_floor_mb > kMaxDiskFloorMb) return "disk floor too large";
  if (o.window_per_thread == 0) return "the reorder window must be at least 1";
  if (o.build.commit.empty() || o.build.binary_sha256.empty()) return "no build info";
  return std::nullopt;
}

// Free bytes on the volume that holds (or will hold) the run directory.
std::uint64_t default_free_bytes(const fs::path& dir) {
  fs::path existing = fs::absolute(dir);
  while (!fs::exists(existing) && existing.has_parent_path() &&
         existing != existing.parent_path()) {
    existing = existing.parent_path();
  }
  return fs::space(existing).available;
}

std::string timestamp() {
  const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm utc{};
  gmtime_r(&now, &utc);
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return text;
}

std::string state_summary(const JournalState& s) {
  return "shard " + std::to_string(s.shard) + " bytes " + std::to_string(s.shard_bytes) +
         " next_game " + std::to_string(s.next_game) + " records " +
         std::to_string(s.counts.records) + " positions " + std::to_string(s.counts.positions);
}

// Progress lines, with the wall-clock time, to the caller's stream and to log.txt. A gap between
// timestamps of checkpoints shows a sleep of the machine.
class Log {
 public:
  Log(std::ostream& out, fs::path path) : out_(out), path_(std::move(path)) {}
  void line(const std::string& text) {
    const std::string stamped = timestamp() + " " + text + "\n";
    out_ << stamped << std::flush;
    // Opened at the first line, so a run refused before it logs anything leaves no log.txt.
    if (!file_.is_open()) file_.open(path_, std::ios::app);
    file_ << stamped << std::flush;
  }

 private:
  std::ostream& out_;
  fs::path path_;
  std::ofstream file_;
};

// State shared between the workers and the writer, guarded by `mutex`.
struct Shared {
  std::mutex mutex;
  // The writer waits on `ready` for the next game; workers wait on `space` for the window to move.
  std::condition_variable ready;
  std::condition_variable space;
  std::uint64_t next_index = 0;
  std::uint64_t next_write = 0;
  // The reorder buffer: finished games by index, until the writer reaches them.
  std::map<std::uint64_t, GameOutput> pending;
  // Set by the writer (disk floor, error) or by a failing worker: no new game is taken. This is
  // not the stop flag, which only the signal path writes.
  bool halt = false;
  int running = 0;
  std::string worker_error;
};

void play_games(const RunOptions& options, const std::atomic<bool>& stop, Shared& shared) {
  TranspositionTable tt(options.hash_mb);
  const std::uint64_t window =
      options.window_per_thread * static_cast<std::uint64_t>(options.threads);
  for (;;) {
    std::uint64_t index = 0;
    {
      std::unique_lock lock(shared.mutex);
      bool take = false;
      while (!take) {
        // The stop flag is read here, before a game is taken, and nowhere inside a game: the
        // search never sees it, so a stop cannot change a label (run.hpp).
        if (shared.halt || stop.load() || shared.next_index >= options.games) return;
        take = shared.next_index < shared.next_write + window;
        if (!take) shared.space.wait_for(lock, kPoll);
      }
      index = shared.next_index++;
    }
    if (options.on_game_started) options.on_game_started(index);
    GameOutput output = game_output(play_game(options.seed, index, options.game, tt));
    {
      const std::lock_guard lock(shared.mutex);
      shared.pending.emplace(index, std::move(output));
    }
    shared.ready.notify_one();
  }
}

// Any failure, the table allocation included, halts the run with kError instead of ending the
// process; the games written up to the last checkpoint stay valid.
void worker(const RunOptions& options, const std::atomic<bool>& stop, Shared& shared) {
  try {
    play_games(options, stop, shared);
  } catch (const std::exception& error) {
    const std::lock_guard lock(shared.mutex);
    shared.halt = true;
    if (shared.worker_error.empty()) shared.worker_error = error.what();
  }
  {
    const std::lock_guard lock(shared.mutex);
    --shared.running;
  }
  shared.ready.notify_one();
}

}  // namespace

std::optional<BuildInfo> parse_build_info(std::string_view text) {
  std::map<std::string, std::string, std::less<>> fields;
  std::istringstream in{std::string(text)};
  for (std::string line; std::getline(in, line);) {
    const std::size_t colon = line.find(": ");
    if (colon != std::string::npos) fields[line.substr(0, colon)] = line.substr(colon + 2);
  }
  BuildInfo info;
  const std::pair<const char*, std::string*> wanted[] = {
      {"commit", &info.commit},
      {"configure", &info.configure},
      {"compiler", &info.compiler},
      {"compiler_version", &info.compiler_version},
      {"binary_sha256", &info.binary_sha256},
  };
  for (const auto& [key, out] : wanted) {
    const auto it = fields.find(key);
    if (it == fields.end() || it->second.empty()) return std::nullopt;
    *out = it->second;
  }
  return info;
}

std::string run_json(const RunOptions& o) {
  const GameSettings& g = o.game;
  const std::vector<std::pair<std::string, std::string>> fields = {
      {"format", json_string("datagen run 1")},
      {"seed", std::to_string(o.seed)},
      {"games", std::to_string(o.games)},
      {"evaluator", json_string(g.evaluator == Evaluator::kHce ? "hce" : "material")},
      {"nodes", std::to_string(g.nodes)},
      {"depth", std::to_string(g.depth)},
      {"random_plies", std::to_string(g.random_plies)},
      {"balance_bound", std::to_string(g.balance_bound)},
      {"opening_attempts", std::to_string(g.opening_attempts)},
      {"max_fullmove", std::to_string(g.max_fullmove)},
      {"win_score", std::to_string(g.win.score)},
      {"win_plies", std::to_string(g.win.plies)},
      {"win_enforce", g.win.enforce ? "true" : "false"},
      {"min_ply", std::to_string(g.filter.min_ply)},
      {"hash_mb", std::to_string(o.hash_mb)},
      // The table actually allocated (the largest power of two that fits, D-021): the engine check
      // of a run must search with a table of the same size.
      {"tt_buckets", std::to_string(TranspositionTable::bucket_count(o.hash_mb))},
      {"shard_records", std::to_string(o.shard_records)},
      {"journal_games", std::to_string(o.journal_games)},
      {"journal_seconds", std::to_string(o.journal_seconds)},
      {"disk_floor_mb", std::to_string(o.disk_floor_mb)},
      {"commit", json_string(o.build.commit)},
      {"configure", json_string(o.build.configure)},
      {"compiler", json_string(o.build.compiler)},
      {"compiler_version", json_string(o.build.compiler_version)},
      {"binary_sha256", json_string(o.build.binary_sha256)},
  };
  std::string text = "{\n";
  for (std::size_t i = 0; i < fields.size(); ++i) {
    text += "  " + json_string(fields[i].first) + ": " + fields[i].second +
            (i + 1 < fields.size() ? ",\n" : "\n");
  }
  return text + "}\n";
}

std::string datagen_usage() {
  return "usage: engine datagen --dir <run dir> --seed <u64> --games <n> [--threads <n>]\n"
         "         --nodes <n> --depth <n> --random-plies <R> --balance-bound <cp>\n"
         "         --opening-attempts <n> --max-fullmove <n> --win-score <cp> --win-plies <n>\n"
         "         --win-enforce <0|1> --min-ply <n> --hash <MiB> --shard-records <n>\n"
         "         --journal-games <n> --journal-seconds <n> --disk-floor-mb <n>\n"
         "         --build-info <BUILD_INFO file> [--resume]\n";
}

std::variant<RunOptions, std::string> parse_datagen_args(const std::vector<std::string>& args) {
  static const std::set<std::string, std::less<>> kValued = {
      "--dir",           "--seed",          "--games",
      "--threads",       "--nodes",         "--depth",
      "--random-plies",  "--balance-bound", "--opening-attempts",
      "--max-fullmove",  "--win-score",     "--win-plies",
      "--win-enforce",   "--min-ply",       "--hash",
      "--shard-records", "--journal-games", "--journal-seconds",
      "--disk-floor-mb", "--build-info"};
  std::map<std::string, std::string, std::less<>> values;
  bool resume = false;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg == "--resume") {
      resume = true;
      continue;
    }
    if (!kValued.contains(arg)) return "unknown argument " + arg;
    if (i + 1 >= args.size()) return arg + " needs a value";
    if (!values.emplace(arg, args[i + 1]).second) return arg + " given twice";
    ++i;
  }
  for (const std::string& key : kValued) {
    if (key != "--threads" && !values.contains(key)) return key + " is required";
  }

  std::string error;
  auto number = [&](const char* key, std::uint64_t max) -> std::uint64_t {
    const auto it = values.find(key);
    if (it == values.end()) return 0;
    const std::string& text = it->second;
    std::uint64_t value = 0;
    // from_chars for an unsigned type refuses a sign, so "-1" fails rather than wrapping.
    const auto [end, status] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (status != std::errc() || end != text.data() + text.size() || text.empty() || value > max) {
      if (error.empty())
        error = std::string(key) + " must be a number from 0 to " + std::to_string(max);
      return 0;
    }
    return value;
  };
  constexpr std::uint64_t kU64 = std::numeric_limits<std::uint64_t>::max();
  constexpr std::uint64_t kInt = static_cast<std::uint64_t>(std::numeric_limits<int>::max());

  RunOptions o;
  o.dir = values["--dir"];
  o.seed = number("--seed", kU64);
  o.games = number("--games", kU64);
  o.threads = values.contains("--threads") ? static_cast<int>(number("--threads", kInt)) : 1;
  o.game.evaluator = Evaluator::kHce;
  o.game.nodes = number("--nodes", kU64);
  o.game.depth = static_cast<int>(number("--depth", kInt));
  o.game.random_plies = static_cast<int>(number("--random-plies", kInt));
  o.game.balance_bound = static_cast<int>(number("--balance-bound", kInt));
  o.game.opening_attempts = static_cast<int>(number("--opening-attempts", kInt));
  o.game.max_fullmove = static_cast<int>(number("--max-fullmove", kInt));
  o.game.win.score = static_cast<int>(number("--win-score", kInt));
  o.game.win.plies = static_cast<int>(number("--win-plies", kInt));
  o.game.win.enforce = number("--win-enforce", 1) == 1;
  o.game.filter.min_ply = static_cast<int>(number("--min-ply", kInt));
  o.hash_mb = static_cast<std::size_t>(number("--hash", TranspositionTable::kMaxMebibytes));
  o.shard_records = number("--shard-records", kU64 / kRecordBytes);
  o.journal_games = number("--journal-games", kU64);
  o.journal_seconds = number("--journal-seconds", kU64);
  o.disk_floor_mb = number("--disk-floor-mb", kMaxDiskFloorMb);
  o.resume = resume;
  if (!error.empty()) return error;

  const fs::path info_path = values["--build-info"];
  std::string info_text;
  try {
    info_text = read_text(info_path);
  } catch (const std::exception& e) {
    return std::string(e.what());
  }
  const std::optional<BuildInfo> info = parse_build_info(info_text);
  if (!info) {
    return info_path.string() +
           " lacks one of commit, configure, compiler, compiler_version, binary_sha256";
  }
  o.build = *info;
  if (const std::optional<std::string> bad = check_options(o)) return *bad;
  return o;
}

RunOutcome run_datagen(const RunOptions& options, const std::atomic<bool>& stop,
                       std::ostream& log_out) {
  if (const std::optional<std::string> bad = check_options(options)) {
    return {RunStatus::kRefused, *bad, std::nullopt};
  }
  const fs::path& dir = options.dir;
  const fs::path run_file = dir / "run.json";
  const std::function<std::uint64_t()> free_bytes =
      options.free_bytes ? options.free_bytes : [&dir] { return default_free_bytes(dir); };
  const std::uint64_t floor = options.disk_floor_mb << 20;
  const std::string expected = run_json(options);

  JournalState state;
  try {
    // Every refusal comes before the first write, so a refused run leaves the directory as it was.
    if (options.resume) {
      if (!fs::exists(run_file)) {
        return {RunStatus::kRefused, "no run to resume in " + dir.string(), std::nullopt};
      }
      const std::string stored = read_text(run_file);
      if (stored != expected) {
        return {RunStatus::kRefused, run_json_difference(stored, expected), std::nullopt};
      }
      const std::optional<JournalState> journal = fs::exists(journal_path(dir))
                                                      ? parse_journal(read_text(journal_path(dir)))
                                                      : std::nullopt;
      if (!journal) {
        return {RunStatus::kRefused,
                "the journal of " + dir.string() +
                    " is missing or not readable; a run stopped before its first checkpoint has "
                    "written no game, so delete the directory and start again",
                std::nullopt};
      }
      state = *journal;
    } else if (fs::exists(dir) && !fs::is_empty(dir)) {
      return {RunStatus::kRefused,
              dir.string() + " is not empty; pass --resume to continue the run in it",
              std::nullopt};
    }
    if (free_bytes() < floor) {
      return {RunStatus::kRefused, "free space is below the disk floor", std::nullopt};
    }
    if (!options.resume) {
      fs::create_directories(dir);
      replace_file(run_file, expected);
    }
  } catch (const std::exception& error) {
    return {RunStatus::kError, error.what(), std::nullopt};
  }

  Log log(log_out, dir / "log.txt");
  Shared shared;
  std::vector<std::thread> workers;
  auto join_workers = [&] {
    {
      const std::lock_guard lock(shared.mutex);
      shared.halt = true;
    }
    shared.space.notify_all();
    for (std::thread& t : workers) t.join();
    workers.clear();
  };

  std::optional<ShardWriter> writer;
  bool disk_stop = false;
  try {
    writer.emplace(dir, state, options.shard_records, options.fault);
    if (!options.resume) writer->checkpoint();
    log.line(std::string(options.resume ? "resume" : "start") + " seed " +
             std::to_string(options.seed) + " games " + std::to_string(options.games) +
             " threads " + std::to_string(options.threads) + " " + state_summary(writer->state()));

    shared.next_index = writer->state().next_game;
    shared.next_write = writer->state().next_game;
    shared.running = options.threads;
    if (shared.next_index < options.games) {
      for (int i = 0; i < options.threads; ++i) {
        workers.emplace_back(worker, std::cref(options), std::cref(stop), std::ref(shared));
      }
    } else {
      shared.running = 0;
    }

    std::uint64_t written = 0;
    std::uint64_t since_checkpoint = 0;
    auto last_checkpoint = std::chrono::steady_clock::now();
    for (;;) {
      std::optional<GameOutput> game;
      {
        std::unique_lock lock(shared.mutex);
        for (;;) {
          if (shared.halt) break;
          // The reorder buffer releases only the next game in index order, so the bytes do not
          // depend on which worker finishes first.
          const auto it = shared.pending.find(shared.next_write);
          if (it != shared.pending.end()) {
            game = std::move(it->second);
            shared.pending.erase(it);
            break;
          }
          // Every game taken was finished and put in the buffer before its worker exited, so with
          // no worker left the next game will never come.
          if (shared.running == 0) break;
          shared.ready.wait_for(lock, kPoll);
        }
      }
      if (!game) break;

      if (!game->records.empty() && writer->shard_full()) {
        if (free_bytes() < floor) {
          disk_stop = true;
          break;
        }
        writer->roll();
        log.line("shard " + std::to_string(writer->state().shard - 1) + " finished; " +
                 state_summary(writer->state()));
      }
      writer->add(*game);
      {
        const std::lock_guard lock(shared.mutex);
        shared.next_write = game->index + 1;
      }
      shared.space.notify_all();
      ++written;
      ++since_checkpoint;
      if (options.on_game_written) options.on_game_written(written);
      const auto now = std::chrono::steady_clock::now();
      if (since_checkpoint >= options.journal_games ||
          now - last_checkpoint >= std::chrono::seconds(options.journal_seconds)) {
        writer->checkpoint();
        log.line("checkpoint " + state_summary(writer->state()));
        since_checkpoint = 0;
        last_checkpoint = now;
      }
    }
    join_workers();
    if (!shared.worker_error.empty()) {
      log.line("error: " + shared.worker_error);
      return {RunStatus::kError, shared.worker_error, std::nullopt};
    }
    writer->checkpoint();
  } catch (const std::exception& error) {
    join_workers();
    // A writer that failed its checks has changed nothing, and neither does the log.
    if (writer) log.line(std::string("error: ") + error.what());
    // The writer is destroyed without writing its buffer, as in a crash; the journal holds the
    // last checkpoint.
    return {RunStatus::kError, error.what(), std::nullopt};
  }

  const JournalState& final_state = writer->state();
  if (final_state.next_game >= options.games) {
    log.line("complete " + state_summary(final_state));
    return {RunStatus::kComplete, "complete: " + state_summary(final_state), final_state};
  }
  const std::string reason = disk_stop ? "free space below the disk floor" : "stop requested";
  log.line("stopped (" + reason + ") " + state_summary(final_state));
  return {RunStatus::kStopped,
          "stopped (" + reason + "); resume with --resume: " + state_summary(final_state),
          final_state};
}

namespace {

std::atomic<bool>* g_stop = nullptr;

// Async-signal-safe: a lock-free atomic exchange and _exit only.
void on_stop_signal(int) {
  if (g_stop->exchange(true)) _exit(130);
}

}  // namespace

void install_stop_signals(std::atomic<bool>& stop) {
  // A lock-based atomic could deadlock if the signal arrived while the lock was held.
  static_assert(std::atomic<bool>::is_always_lock_free);
  g_stop = &stop;
  struct sigaction action{};
  action.sa_handler = on_stop_signal;
  sigemptyset(&action.sa_mask);
  // A blocking write to standard error (a pipe under a driver) is restarted instead of failing with
  // EINTR, which would leave std::cerr in a failed state.
  action.sa_flags = SA_RESTART;
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
}

}  // namespace engine::datagen
