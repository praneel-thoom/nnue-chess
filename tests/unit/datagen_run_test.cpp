// Datagen runs (src/datagen/run.hpp): the output bytes do not depend on the thread count, a stop
// (by the stop flag, the disk floor or a crash) followed by a resume gives the bytes of the
// uninterrupted run, and a resume with other parameters or another build is refused.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

#include "datagen/game.hpp"
#include "datagen/run.hpp"
#include "datagen/writer.hpp"
#include "search/score.hpp"
#include "search/tt.hpp"

namespace engine::datagen {
namespace {

namespace fs = std::filesystem;

class TempDir {
 public:
  TempDir() {
    std::random_device device;
    path_ = fs::temp_directory_path() /
            ("nnue-datagen-run-" + std::to_string(device()) + "-" + std::to_string(device()));
    fs::create_directories(path_);
  }
  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path_, ignored);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

std::string read_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  // Through rdbuf, not std::string(istreambuf_iterator, ...): GCC 13 at -O3 reports a false
  // -Wnull-dereference inside libstdc++ for the iterator constructor.
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

void write_file(const fs::path& path, std::string_view text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
}

// Shard files by name, with their bytes.
std::map<std::string, std::string> shards(const fs::path& dir) {
  std::map<std::string, std::string> files;
  for (int shard = 0; fs::exists(shard_path(dir, shard)); ++shard) {
    files[shard_path(dir, shard).filename().string()] = read_file(shard_path(dir, shard));
  }
  return files;
}

// Every file the output consists of: shards, journal and run file. log.txt holds wall-clock times
// and the thread count, so it is not compared.
std::map<std::string, std::string> output_files(const fs::path& dir) {
  std::map<std::string, std::string> files = shards(dir);
  files["journal"] = read_file(journal_path(dir));
  files["run.json"] = read_file(dir / "run.json");
  return files;
}

std::uint64_t fnv1a(const std::map<std::string, std::string>& files) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const auto& [name, bytes] : files) {
    for (const char c : name + bytes) {
      hash ^= static_cast<unsigned char>(c);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

BuildInfo test_build() {
  return {"0123456789abcdef0123456789abcdef01234567", "cmake -S . -B build-datagen", "/usr/bin/c++",
          "test compiler 1.0", std::string(64, 'a')};
}

// Test values throughout, not the pilot's (D-030). A small shard target makes the run roll over
// several times, and a small checkpoint interval gives several journal updates. A reorder window
// of one game per thread bounds the games started when a test sets the stop flag after n written
// games to at most n + threads, so a stop always leaves games unplayed, however the threads are
// scheduled.
RunOptions test_options(const fs::path& dir) {
  RunOptions options;
  options.dir = dir / "run";
  options.seed = 20261224;
  options.games = 12;
  options.threads = 1;
  options.game.evaluator = Evaluator::kHce;
  options.game.nodes = 200;
  options.game.depth = kMaxDepth;
  options.game.random_plies = 8;
  options.game.balance_bound = 300;
  options.game.opening_attempts = 10;
  options.game.max_fullmove = 254;
  options.game.win = {1000, 4, false};
  options.game.filter = {8};
  options.hash_mb = 1;
  options.shard_records = 40;
  options.journal_games = 3;
  options.journal_seconds = 3600;
  options.disk_floor_mb = 1;
  options.build = test_build();
  options.window_per_thread = 1;
  return options;
}

RunOutcome run(const RunOptions& options) {
  const std::atomic<bool> stop{false};
  std::ostringstream log;
  return run_datagen(options, stop, log);
}

// The uninterrupted run of test_options, at one thread.
std::map<std::string, std::string> reference_output() {
  TempDir dir;
  const RunOptions options = test_options(dir.path());
  const RunOutcome outcome = run(options);
  EXPECT_EQ(outcome.status, RunStatus::kComplete) << outcome.message;
  return output_files(options.dir);
}

// The output does not depend on the thread count (D-030): the reorder buffer writes games in index
// order whatever order they finish in. Also run once under ThreadSanitizer (local build-tsan).
TEST(DatagenRun, ThreadCountDoesNotChangeTheBytes) {
  std::map<std::string, std::string> first;
  for (const int threads : {1, 4, 3}) {
    TempDir dir;
    RunOptions options = test_options(dir.path());
    options.threads = threads;
    // Four threads with the default window as well as three with the narrow one.
    if (threads == 4) options.window_per_thread = RunOptions{}.window_per_thread;
    const RunOutcome outcome = run(options);
    ASSERT_EQ(outcome.status, RunStatus::kComplete) << outcome.message;
    const std::map<std::string, std::string> files = output_files(options.dir);
    std::printf("threads %d: %zu shards, %llu records, hash %016llx\n", threads,
                shards(options.dir).size(),
                static_cast<unsigned long long>(outcome.journal->counts.records),
                static_cast<unsigned long long>(fnv1a(files)));
    if (threads == 1) {
      first = files;
      // The test is only meaningful if the run rolls over and writes records.
      EXPECT_GE(shards(options.dir).size(), 3U);
      EXPECT_EQ(outcome.journal->next_game, options.games);
    } else {
      EXPECT_EQ(files, first) << "threads " << threads;
    }
  }
}

// Stop with the stop flag after a few games, then resume (with another thread count, which the run
// file does not record): the bytes are those of the uninterrupted run.
TEST(DatagenRun, StopThenResumeGivesTheSameBytes) {
  const std::map<std::string, std::string> reference = reference_output();
  TempDir dir;
  RunOptions options = test_options(dir.path());
  options.threads = 2;
  std::atomic<bool> stop{false};
  options.on_game_written = [&stop](std::uint64_t written) {
    if (written == 4) stop.store(true);
  };
  std::ostringstream log;
  const RunOutcome stopped = run_datagen(options, stop, log);
  ASSERT_EQ(stopped.status, RunStatus::kStopped) << stopped.message;
  ASSERT_TRUE(stopped.journal.has_value());
  EXPECT_GE(stopped.journal->next_game, 4U);
  EXPECT_LT(stopped.journal->next_game, options.games);

  options.on_game_written = nullptr;
  options.resume = true;
  options.threads = 3;
  const RunOutcome resumed = run(options);
  ASSERT_EQ(resumed.status, RunStatus::kComplete) << resumed.message;
  EXPECT_EQ(output_files(options.dir), reference);
}

// A stop while other workers are in the middle of games: they finish their games, which are
// written, and nothing interrupts a search (the flag never reaches SearchLimits::stop). If it did,
// the games in flight would get other labels and the bytes would differ from the reference.
TEST(DatagenRun, GracefulStopDuringRunningGamesGivesTheSameBytes) {
  const std::map<std::string, std::string> reference = reference_output();
  TempDir dir;
  RunOptions options = test_options(dir.path());
  options.threads = 4;
  std::atomic<bool> stop{false};
  std::atomic<int> started{0};
  options.on_game_started = [&started](std::uint64_t) { ++started; };
  // The stop is set after game 0 is written, and only once the other three workers have taken
  // games 1 to 3 (the window of one game per thread lets them), so it always comes while they
  // play, however the threads are scheduled.
  options.on_game_written = [&stop, &started](std::uint64_t written) {
    if (written != 1) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (started.load() < 4 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    stop.store(true);
  };
  std::ostringstream log;
  const RunOutcome stopped = run_datagen(options, stop, log);
  ASSERT_EQ(stopped.status, RunStatus::kStopped) << stopped.message;
  ASSERT_GE(started.load(), 4);
  // The games running at the stop were finished and written.
  EXPECT_GE(stopped.journal->next_game, 4U);
  EXPECT_EQ(stopped.journal->next_game, static_cast<std::uint64_t>(started.load()));
  EXPECT_LT(stopped.journal->next_game, options.games);

  options.on_game_written = nullptr;
  options.on_game_started = nullptr;
  options.resume = true;
  const RunOutcome resumed = run(options);
  ASSERT_EQ(resumed.status, RunStatus::kComplete) << resumed.message;
  EXPECT_EQ(output_files(options.dir), reference);
}

RunOptions stopped_run(const fs::path& dir, std::uint64_t after_games) {
  RunOptions options = test_options(dir);
  std::atomic<bool> stop{false};
  options.on_game_written = [&stop, after_games](std::uint64_t written) {
    if (written == after_games) stop.store(true);
  };
  std::ostringstream log;
  const RunOutcome outcome = run_datagen(options, stop, log);
  EXPECT_EQ(outcome.status, RunStatus::kStopped) << outcome.message;
  options.on_game_written = nullptr;
  options.resume = true;
  return options;
}

TEST(DatagenRun, ResumeTruncatesBytesPastTheJournal) {
  const std::map<std::string, std::string> reference = reference_output();
  TempDir dir;
  const RunOptions options = stopped_run(dir.path(), 5);
  const std::optional<JournalState> state = parse_journal(read_file(journal_path(options.dir)));
  ASSERT_TRUE(state.has_value());
  {
    std::ofstream out(shard_path(options.dir, state->shard), std::ios::binary | std::ios::app);
    out << std::string(45, '\x7f');
  }
  const RunOutcome resumed = run(options);
  ASSERT_EQ(resumed.status, RunStatus::kComplete) << resumed.message;
  EXPECT_EQ(output_files(options.dir), reference);
}

// A crash (here a simulated one, thrown between the data sync and the journal of a checkpoint)
// loses the output after the last journal; the resume plays those games again. The crash comes at
// each of several checkpoints in turn: the second checkpoint of a rollover has no buffered records,
// so a single crash point could miss the case where the journal order matters.
TEST(DatagenRun, CrashThenResumeGivesTheSameBytes) {
  const std::map<std::string, std::string> reference = reference_output();
  for (int crash_at = 2; crash_at <= 6; ++crash_at) {
    TempDir dir;
    RunOptions options = test_options(dir.path());
    options.threads = 4;
    int synced = 0;
    options.fault = [&synced, crash_at](std::string_view point) {
      if (point == "data-synced" && ++synced == crash_at) {
        throw std::runtime_error("simulated crash");
      }
    };
    const RunOutcome crashed = run(options);
    ASSERT_EQ(crashed.status, RunStatus::kError) << "crash at checkpoint " << crash_at;
    EXPECT_NE(crashed.message.find("simulated crash"), std::string::npos) << crashed.message;

    options.fault = nullptr;
    options.resume = true;
    const RunOutcome resumed = run(options);
    ASSERT_EQ(resumed.status, RunStatus::kComplete)
        << "crash at checkpoint " << crash_at << ": " << resumed.message;
    EXPECT_EQ(output_files(options.dir), reference) << "crash at checkpoint " << crash_at;
  }
}

TEST(DatagenRun, ResumeRefusesAnotherParameterOrBuild) {
  TempDir dir;
  const RunOptions options = stopped_run(dir.path(), 4);
  const std::map<std::string, std::string> before = output_files(options.dir);

  struct Case {
    const char* name;
    void (*change)(RunOptions&);
  };
  const Case cases[] = {
      {"nodes", [](RunOptions& o) { o.game.nodes = 201; }},
      {"seed", [](RunOptions& o) { o.seed = 1; }},
      {"games", [](RunOptions& o) { o.games = 13; }},
      {"min_ply", [](RunOptions& o) { o.game.filter.min_ply = 9; }},
      {"win_enforce", [](RunOptions& o) { o.game.win.enforce = true; }},
      {"shard_records", [](RunOptions& o) { o.shard_records = 41; }},
      {"disk_floor_mb", [](RunOptions& o) { o.disk_floor_mb = 2; }},
      {"binary_sha256", [](RunOptions& o) { o.build.binary_sha256 = std::string(64, 'b'); }},
      {"commit", [](RunOptions& o) { o.build.commit[0] = '1'; }},
  };
  for (const Case& c : cases) {
    RunOptions changed = options;
    c.change(changed);
    const RunOutcome outcome = run(changed);
    EXPECT_EQ(outcome.status, RunStatus::kRefused) << c.name;
    EXPECT_NE(outcome.message.find(c.name), std::string::npos) << c.name << ": " << outcome.message;
    EXPECT_EQ(output_files(options.dir), before) << c.name;
  }
}

TEST(DatagenRun, NewRunRefusesAnExistingRunDirectory) {
  TempDir dir;
  const RunOptions options = test_options(dir.path());
  RunOptions small = options;
  small.games = 2;
  ASSERT_EQ(run(small).status, RunStatus::kComplete);
  const std::map<std::string, std::string> before = output_files(options.dir);
  EXPECT_EQ(run(small).status, RunStatus::kRefused);
  EXPECT_EQ(output_files(options.dir), before);
}

TEST(DatagenRun, ResumeRefusesAMissingRun) {
  TempDir dir;
  RunOptions options = test_options(dir.path());
  options.resume = true;
  EXPECT_EQ(run(options).status, RunStatus::kRefused);
  EXPECT_FALSE(fs::exists(options.dir / "run.json"));
}

TEST(DatagenRun, ResumeRefusesARunWithoutAJournal) {
  TempDir dir;
  RunOptions options = test_options(dir.path());
  fs::create_directories(options.dir);
  write_file(options.dir / "run.json", run_json(options));
  options.resume = true;
  const RunOutcome outcome = run(options);
  EXPECT_EQ(outcome.status, RunStatus::kRefused);
  EXPECT_NE(outcome.message.find("delete the directory"), std::string::npos) << outcome.message;
  EXPECT_FALSE(fs::exists(options.dir / "log.txt"));
}

// A journal of the format before the fallback counts names its version (D-032) and changes nothing.
TEST(DatagenRun, ResumeRefusesAVersionOneJournal) {
  TempDir dir;
  RunOptions options = test_options(dir.path());
  options.games = 2;
  ASSERT_EQ(run(options).status, RunStatus::kComplete);
  std::string journal = read_file(journal_path(options.dir));
  journal.replace(0, 17, "datagen journal 1");
  write_file(journal_path(options.dir), journal);
  const std::map<std::string, std::string> before = output_files(options.dir);
  options.resume = true;
  const RunOutcome outcome = run(options);
  EXPECT_EQ(outcome.status, RunStatus::kRefused);
  EXPECT_NE(outcome.message.find("format version 1"), std::string::npos) << outcome.message;
  EXPECT_EQ(output_files(options.dir), before);
}

TEST(DatagenRun, ResumeOfACompleteRunChangesNothing) {
  TempDir dir;
  RunOptions options = test_options(dir.path());
  options.games = 3;
  ASSERT_EQ(run(options).status, RunStatus::kComplete);
  const std::map<std::string, std::string> before = output_files(options.dir);
  options.resume = true;
  EXPECT_EQ(run(options).status, RunStatus::kComplete);
  EXPECT_EQ(output_files(options.dir), before);
}

TEST(DatagenRun, DiskFloorAtTheStartRefuses) {
  TempDir dir;
  RunOptions options = test_options(dir.path());
  options.free_bytes = [] { return std::uint64_t{0}; };
  const RunOutcome outcome = run(options);
  EXPECT_EQ(outcome.status, RunStatus::kRefused);
  EXPECT_FALSE(fs::exists(options.dir / "run.json"));
}

// Free space below the floor before a new shard stops the run gracefully; a resume with space
// completes it with the same bytes.
TEST(DatagenRun, DiskFloorBeforeANewShardStops) {
  const std::map<std::string, std::string> reference = reference_output();
  TempDir dir;
  RunOptions options = test_options(dir.path());
  int calls = 0;
  options.free_bytes = [&calls] {
    return ++calls == 1 ? std::uint64_t{1} << 40 : std::uint64_t{0};
  };
  const RunOutcome stopped = run(options);
  ASSERT_EQ(stopped.status, RunStatus::kStopped) << stopped.message;
  EXPECT_EQ(stopped.journal->shard, 0);
  EXPECT_GE(stopped.journal->shard_bytes, options.shard_records * kRecordBytes);
  EXPECT_FALSE(fs::exists(shard_path(options.dir, 1)));

  options.free_bytes = nullptr;
  options.resume = true;
  const RunOutcome resumed = run(options);
  ASSERT_EQ(resumed.status, RunStatus::kComplete) << resumed.message;
  EXPECT_EQ(output_files(options.dir), reference);
}

// Every field that affects the output or identifies the build changes run.json, so a resume that
// differs in any of them is refused. A new GameSettings field must join this list and run_json.
TEST(DatagenRun, RunJsonChangesWithEveryRecordedField) {
  TempDir dir;
  const RunOptions options = test_options(dir.path());
  const std::string text = run_json(options);
  struct Case {
    const char* key;
    void (*change)(RunOptions&);
  };
  const Case cases[] = {
      {"seed", [](RunOptions& o) { o.seed += 1; }},
      {"games", [](RunOptions& o) { o.games += 1; }},
      {"evaluator", [](RunOptions& o) { o.game.evaluator = Evaluator::kMaterial; }},
      {"nodes", [](RunOptions& o) { o.game.nodes += 1; }},
      {"depth", [](RunOptions& o) { o.game.depth -= 1; }},
      {"random_plies", [](RunOptions& o) { o.game.random_plies -= 1; }},
      {"balance_bound", [](RunOptions& o) { o.game.balance_bound += 1; }},
      {"opening_attempts", [](RunOptions& o) { o.game.opening_attempts += 1; }},
      {"max_fullmove", [](RunOptions& o) { o.game.max_fullmove -= 1; }},
      {"win_score", [](RunOptions& o) { o.game.win.score += 1; }},
      {"win_plies", [](RunOptions& o) { o.game.win.plies += 1; }},
      {"win_enforce", [](RunOptions& o) { o.game.win.enforce = !o.game.win.enforce; }},
      {"min_ply", [](RunOptions& o) { o.game.filter.min_ply += 1; }},
      {"hash_mb", [](RunOptions& o) { o.hash_mb += 1; }},
      {"shard_records", [](RunOptions& o) { o.shard_records += 1; }},
      {"journal_games", [](RunOptions& o) { o.journal_games += 1; }},
      {"journal_seconds", [](RunOptions& o) { o.journal_seconds += 1; }},
      {"disk_floor_mb", [](RunOptions& o) { o.disk_floor_mb += 1; }},
      {"commit", [](RunOptions& o) { o.build.commit += "x"; }},
      {"configure", [](RunOptions& o) { o.build.configure += "x"; }},
      {"compiler", [](RunOptions& o) { o.build.compiler += "x"; }},
      {"compiler_version", [](RunOptions& o) { o.build.compiler_version += "x"; }},
      {"binary_sha256", [](RunOptions& o) { o.build.binary_sha256 += "x"; }},
  };
  for (const Case& c : cases) {
    RunOptions changed = options;
    c.change(changed);
    const std::string other = run_json(changed);
    EXPECT_NE(other, text) << c.key;
    std::istringstream a(text);
    std::istringstream b(other);
    // The line named by the key differs, and no other, except that the table size in MiB also
    // changes the number of buckets allocated.
    const std::string key = c.key;
    int differing = 0;
    for (std::string x, y; std::getline(a, x) && std::getline(b, y);) {
      if (x == y) continue;
      ++differing;
      const bool named = x.find("\"" + key + "\":") != std::string::npos ||
                         (key == "hash_mb" && x.find("\"tt_buckets\":") != std::string::npos);
      EXPECT_TRUE(named) << key << ": " << x;
    }
    EXPECT_EQ(differing, key == "hash_mb" ? 2 : 1) << key;
  }
}

TEST(DatagenRun, RunJsonRecordsTheOutputParametersOnly) {
  TempDir dir;
  const RunOptions options = test_options(dir.path());
  const std::string text = run_json(options);
  for (const char* expected :
       {"\"seed\": 20261224,", "\"games\": 12,", "\"evaluator\": \"hce\",", "\"nodes\": 200,",
        "\"random_plies\": 8,", "\"win_enforce\": false,", "\"hash_mb\": 1,",
        "\"binary_sha256\": \"aaaa", "\"commit\": \"0123456789abcdef"}) {
    EXPECT_NE(text.find(expected), std::string::npos) << expected << "\n" << text;
  }
  // The allocated table, which the engine check of a run needs (UCI Hash takes the largest power
  // of two that fits).
  EXPECT_NE(text.find("\"tt_buckets\": " + std::to_string(TranspositionTable::bucket_count(1))),
            std::string::npos);
  RunOptions other = options;
  other.threads = 4;
  other.dir = dir.path() / "elsewhere";
  EXPECT_EQ(run_json(other), text);
  other.game.depth = 9;
  EXPECT_NE(run_json(other), text);
  // Quotes and backslashes in build strings stay valid JSON.
  other = options;
  other.build.configure = "cmake \"-DX=a\\b\"";
  EXPECT_NE(run_json(other).find("\"configure\": \"cmake \\\"-DX=a\\\\b\\\"\""), std::string::npos)
      << run_json(other);
}

TEST(DatagenBuildInfo, Parse) {
  const std::string text =
      "commit: 0123\nconfigure: cmake -S a -B b\ncompiler: /usr/bin/c++\n"
      "compiler_version: Apple clang version 21.0.0 (x)\nbinary_sha256: beef\n";
  const std::optional<BuildInfo> info = parse_build_info(text);
  ASSERT_TRUE(info.has_value());
  EXPECT_EQ(info->commit, "0123");
  EXPECT_EQ(info->configure, "cmake -S a -B b");
  EXPECT_EQ(info->compiler, "/usr/bin/c++");
  EXPECT_EQ(info->compiler_version, "Apple clang version 21.0.0 (x)");
  EXPECT_EQ(info->binary_sha256, "beef");
  EXPECT_FALSE(parse_build_info("commit: 0123\n").has_value());
  std::string empty_sha = text;
  empty_sha.replace(empty_sha.find("beef"), 4, "");
  EXPECT_FALSE(parse_build_info(empty_sha).has_value());
}

std::vector<std::string> full_args(const fs::path& build_info) {
  return {"--dir",
          "out/run",
          "--seed",
          "7",
          "--games",
          "1000",
          "--threads",
          "4",
          "--nodes",
          "5000",
          "--depth",
          "64",
          "--random-plies",
          "8",
          "--balance-bound",
          "300",
          "--opening-attempts",
          "10",
          "--max-fullmove",
          "254",
          "--win-score",
          "1000",
          "--win-plies",
          "4",
          "--win-enforce",
          "0",
          "--min-ply",
          "8",
          "--hash",
          "16",
          "--shard-records",
          "10000000",
          "--journal-games",
          "100",
          "--journal-seconds",
          "60",
          "--disk-floor-mb",
          "10240",
          "--build-info",
          build_info.string()};
}

TEST(DatagenArgs, ParsesEveryOption) {
  TempDir dir;
  const fs::path info = dir.path() / "BUILD_INFO";
  write_file(info,
             "commit: c\nconfigure: cfg\ncompiler: cc\ncompiler_version: v\nbinary_sha256: s\n");
  std::vector<std::string> args = full_args(info);
  args.push_back("--resume");
  const auto parsed = parse_datagen_args(args);
  ASSERT_TRUE(std::holds_alternative<RunOptions>(parsed)) << std::get<std::string>(parsed);
  const RunOptions& o = std::get<RunOptions>(parsed);
  EXPECT_EQ(o.dir, fs::path("out/run"));
  EXPECT_EQ(o.seed, 7U);
  EXPECT_EQ(o.games, 1000U);
  EXPECT_EQ(o.threads, 4);
  EXPECT_EQ(o.game.evaluator, Evaluator::kHce);
  EXPECT_EQ(o.game.nodes, 5000U);
  EXPECT_EQ(o.game.depth, 64);
  EXPECT_EQ(o.game.random_plies, 8);
  EXPECT_EQ(o.game.balance_bound, 300);
  EXPECT_EQ(o.game.opening_attempts, 10);
  EXPECT_EQ(o.game.max_fullmove, 254);
  EXPECT_EQ(o.game.win.score, 1000);
  EXPECT_EQ(o.game.win.plies, 4);
  EXPECT_FALSE(o.game.win.enforce);
  EXPECT_EQ(o.game.filter.min_ply, 8);
  EXPECT_EQ(o.hash_mb, 16U);
  EXPECT_EQ(o.shard_records, 10000000U);
  EXPECT_EQ(o.journal_games, 100U);
  EXPECT_EQ(o.journal_seconds, 60U);
  EXPECT_EQ(o.disk_floor_mb, 10240U);
  EXPECT_EQ(o.build.commit, "c");
  EXPECT_EQ(o.build.binary_sha256, "s");
  EXPECT_TRUE(o.resume);
}

TEST(DatagenArgs, Refusals) {
  TempDir dir;
  const fs::path info = dir.path() / "BUILD_INFO";
  write_file(info,
             "commit: c\nconfigure: cfg\ncompiler: cc\ncompiler_version: v\nbinary_sha256: s\n");
  auto with = [&info](const std::string& option, const std::string& value) {
    std::vector<std::string> args = full_args(info);
    for (std::size_t i = 0; i + 1 < args.size(); i += 2) {
      if (args[i] == option) args[i + 1] = value;
    }
    return parse_datagen_args(args);
  };
  auto without = [&info](const std::string& option) {
    std::vector<std::string> args = full_args(info);
    for (std::size_t i = 0; i + 1 < args.size(); i += 2) {
      if (args[i] == option) {
        args.erase(args.begin() + static_cast<std::ptrdiff_t>(i),
                   args.begin() + 2 + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
    return parse_datagen_args(args);
  };
  auto refused = [](const std::variant<RunOptions, std::string>& parsed) {
    return std::holds_alternative<std::string>(parsed);
  };
  EXPECT_FALSE(refused(with("--seed", "18446744073709551615")));
  EXPECT_TRUE(refused(without("--nodes")));
  EXPECT_TRUE(refused(without("--build-info")));
  EXPECT_TRUE(refused(with("--games", "12x")));
  EXPECT_TRUE(refused(with("--games", "-1")));
  EXPECT_TRUE(refused(with("--games", "0")));
  EXPECT_TRUE(refused(with("--seed", "18446744073709551616")));
  EXPECT_TRUE(refused(with("--threads", "0")));
  EXPECT_TRUE(refused(with("--hash", "0")));
  EXPECT_TRUE(refused(with("--shard-records", "0")));
  EXPECT_TRUE(refused(with("--journal-games", "0")));
  EXPECT_TRUE(refused(with("--journal-seconds", "0")));
  EXPECT_TRUE(refused(with("--journal-seconds", "1000001")));
  EXPECT_FALSE(refused(with("--journal-seconds", "1000000")));
  EXPECT_TRUE(refused(with("--win-enforce", "2")));
  // Game settings that GameSettings::valid refuses: fewer early plies dropped than random plies.
  EXPECT_TRUE(refused(with("--min-ply", "7")));
  EXPECT_TRUE(refused(with("--max-fullmove", "255")));
  EXPECT_TRUE(refused(with("--build-info", (dir.path() / "missing").string())));
  write_file(info, "commit: c\n");
  EXPECT_TRUE(refused(with("--seed", "7")));

  std::vector<std::string> args = full_args(dir.path() / "BUILD_INFO");
  args.push_back("--unknown");
  EXPECT_TRUE(refused(parse_datagen_args(args)));
  args = full_args(dir.path() / "BUILD_INFO");
  args.pop_back();
  EXPECT_TRUE(refused(parse_datagen_args(args)));
}

// The first SIGINT only sets the flag. (A second one would end the process, so it is not raised.)
TEST(DatagenSignals, FirstSignalSetsTheStopFlag) {
  static std::atomic<bool> stop{false};
  install_stop_signals(stop);
  EXPECT_FALSE(stop.load());
  std::raise(SIGINT);
  EXPECT_TRUE(stop.load());
  std::signal(SIGINT, SIG_DFL);
  std::signal(SIGTERM, SIG_DFL);
}

}  // namespace
}  // namespace engine::datagen
