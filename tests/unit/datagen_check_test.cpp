// Datagen validation (src/datagen/check.hpp) and replay (src/datagen/run.hpp): run.json parses back
// exactly, a replayed game gives the stored bytes, and the checker passes a generated run and
// reports each kind of broken record or structure.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "board/position.hpp"
#include "datagen/check.hpp"
#include "datagen/format.hpp"
#include "datagen/game.hpp"
#include "datagen/run.hpp"
#include "datagen/writer.hpp"
#include "search/score.hpp"

namespace engine::datagen {
namespace {

namespace fs = std::filesystem;

class TempDir {
 public:
  TempDir() {
    std::random_device device;
    path_ = fs::temp_directory_path() /
            ("nnue-datagen-check-" + std::to_string(device()) + "-" + std::to_string(device()));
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
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

void write_file(const fs::path& path, std::string_view text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
}

// Test values, not the pilot's (D-030).
RunOptions test_options(const fs::path& dir) {
  RunOptions options;
  options.dir = dir;
  options.seed = 20261224;
  options.games = 6;
  options.threads = 2;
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
  options.shard_records = 60;
  options.journal_games = 2;
  options.journal_seconds = 3600;
  options.disk_floor_mb = 1;
  options.build = {"0123456789abcdef", "cmake -S . -B build-datagen", "/usr/bin/c++", "test 1.0",
                   std::string(64, 'a')};
  return options;
}

// A real run of a few games, made once and shared by the tests that only read it.
const fs::path& generated_run() {
  static TempDir dir;
  static const fs::path path = [] {
    const RunOptions options = test_options(dir.path() / "run");
    const std::atomic<bool> stop{false};
    std::ostringstream log;
    const RunOutcome outcome = run_datagen(options, stop, log);
    EXPECT_EQ(outcome.status, RunStatus::kComplete) << outcome.message;
    return options.dir;
  }();
  return path;
}

void copy_run(const fs::path& from, const fs::path& to) {
  fs::copy(from, to, fs::copy_options::recursive);
}

bool has_failure(const CheckResult& result, std::string_view text) {
  for (const std::string& failure : result.failures) {
    if (failure.find(text) != std::string::npos) return true;
  }
  return false;
}

std::string failures_text(const CheckResult& result) {
  std::string text;
  for (const std::string& failure : result.failures) text += failure + "\n";
  return text;
}

std::uint64_t statistic(const CheckResult& result, const std::string& name) {
  std::istringstream in(result.statistics);
  for (std::string line; std::getline(in, line);) {
    if (line.rfind(name + " ", 0) == 0) return std::stoull(line.substr(name.size() + 1));
  }
  ADD_FAILURE() << "no statistic " << name << " in\n" << result.statistics;
  return 0;
}

// run.json

TEST(DatagenRunJson, ParsesBackExactly) {
  TempDir dir;
  RunOptions options = test_options(dir.path());
  options.build.configure = "cmake \"-DX=a\\b\"";
  options.game.win.enforce = true;
  const std::string text = run_json(options);
  const std::optional<RunOptions> parsed = parse_run_json(text);
  ASSERT_TRUE(parsed.has_value());
  EXPECT_EQ(run_json(*parsed), text);
  EXPECT_EQ(parsed->seed, options.seed);
  EXPECT_EQ(parsed->games, options.games);
  EXPECT_EQ(parsed->game.nodes, options.game.nodes);
  EXPECT_EQ(parsed->game.filter.min_ply, options.game.filter.min_ply);
  EXPECT_TRUE(parsed->game.win.enforce);
  EXPECT_EQ(parsed->hash_mb, options.hash_mb);
  EXPECT_EQ(parsed->build.configure, options.build.configure);
  EXPECT_TRUE(parsed->dir.empty());
}

TEST(DatagenRunJson, RefusesAnythingElse) {
  TempDir dir;
  const std::string text = run_json(test_options(dir.path()));
  EXPECT_FALSE(parse_run_json("").has_value());
  EXPECT_FALSE(parse_run_json(text.substr(0, text.size() - 2)).has_value());
  std::string edited = text;
  edited.replace(edited.find("\"nodes\": 200"), 12, "\"nodes\": 0200");
  EXPECT_FALSE(parse_run_json(edited).has_value());
  edited = text;
  edited.replace(edited.find("\"nodes\": 200"), 12, "\"nodes\": -200");
  EXPECT_FALSE(parse_run_json(edited).has_value());
  edited = text;
  edited.replace(edited.find("\"tt_buckets\": "), 14, "\"tt_buckets\": 1");
  EXPECT_FALSE(parse_run_json(edited).has_value());
  edited = text;
  edited.insert(edited.find("  \"seed\""), "  \"extra\": 1,\n");
  EXPECT_FALSE(parse_run_json(edited).has_value());
  edited = text;
  edited.replace(edited.find("\"datagen run 1\""), 15, "\"datagen run 2\"");
  EXPECT_FALSE(parse_run_json(edited).has_value());
}

// Replay

// The records of each game of a run, by game index (ids are the index in these small runs).
std::map<std::uint64_t, std::string> stored_games(const fs::path& dir) {
  std::map<std::uint64_t, std::string> games;
  for (int shard = 0; fs::exists(shard_path(dir, shard)); ++shard) {
    const std::string bytes = read_file(shard_path(dir, shard));
    for (std::size_t at = 0; at + kRecordBytes <= bytes.size(); at += kRecordBytes) {
      const auto id = static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[at + 30]) |
                                                 static_cast<unsigned char>(bytes[at + 31]) << 8);
      games[id] += bytes.substr(at, kRecordBytes);
    }
  }
  return games;
}

std::string hex(const std::string& bytes) {
  static const char digits[] = "0123456789abcdef";
  std::string text;
  for (const char c : bytes) {
    text += digits[static_cast<unsigned char>(c) >> 4];
    text += digits[static_cast<unsigned char>(c) & 15];
  }
  return text;
}

// The concatenated "record" lines of a replay, as hex.
std::string replay_records(const std::string& text) {
  std::istringstream in(text);
  std::string records;
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("record ", 0) == 0) records += line.substr(7);
  }
  return records;
}

TEST(DatagenReplay, GivesTheStoredBytesOfEveryGame) {
  const fs::path& run = generated_run();
  const std::map<std::uint64_t, std::string> stored = stored_games(run);
  ASSERT_FALSE(stored.empty());
  for (std::uint64_t game = 0; game < 6; ++game) {
    std::ostringstream out;
    std::ostringstream err;
    ASSERT_EQ(replay_command({"--replay", run.string(), "--game", std::to_string(game)}, out, err),
              0)
        << err.str();
    const auto it = stored.find(game);
    EXPECT_EQ(replay_records(out.str()), it == stored.end() ? "" : hex(it->second))
        << "game " << game;
  }
}

TEST(DatagenReplay, TextFormat) {
  const fs::path& run = generated_run();
  std::ostringstream out;
  std::ostringstream err;
  ASSERT_EQ(replay_command({"--replay", run.string(), "--game", "0"}, out, err), 0) << err.str();
  std::istringstream in(out.str());
  std::string header;
  std::getline(in, header);
  EXPECT_EQ(header.rfind("game 0 status ", 0), 0U) << header;
  int plies = 0;
  int records = 0;
  bool record_follows_kept = true;
  std::string previous;
  for (std::string line; std::getline(in, line);) {
    if (line.rfind("ply ", 0) == 0) {
      EXPECT_EQ(line.rfind("ply " + std::to_string(plies) + " ", 0), 0U) << line;
      // Last field: the node count of the depth-1 fallback, 0 if none (D-032).
      const std::size_t at = line.rfind(" fallback ");
      ASSERT_NE(at, std::string::npos) << line;
      const std::string nodes = line.substr(at + 10);
      EXPECT_FALSE(nodes.empty()) << line;
      EXPECT_EQ(nodes.find_first_not_of("0123456789"), std::string::npos) << line;
      ++plies;
    } else if (line.rfind("record ", 0) == 0) {
      EXPECT_EQ(line.size(), 7U + 64U);
      if (previous.find(" verdict kept") == std::string::npos) record_follows_kept = false;
      ++records;
    } else {
      ADD_FAILURE() << "unexpected line " << line;
    }
    previous = line;
  }
  EXPECT_TRUE(record_follows_kept);
  EXPECT_NE(header.find(" plies " + std::to_string(plies) + " "), std::string::npos) << header;
  EXPECT_NE(header.find(" records " + std::to_string(records)), std::string::npos) << header;
}

TEST(DatagenReplay, Refusals) {
  const fs::path& run = generated_run();
  TempDir empty;
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(replay_command({"--replay", run.string(), "--game", "6"}, out, err), 1);
  EXPECT_EQ(replay_command({"--replay", run.string(), "--game", "x"}, out, err), 1);
  EXPECT_EQ(replay_command({"--replay", run.string()}, out, err), 1);
  EXPECT_EQ(replay_command({"--replay", empty.path().string(), "--game", "0"}, out, err), 1);
  EXPECT_TRUE(out.str().empty());
}

// The checker on a real run

TEST(DatagenCheck, PassesAGeneratedRun) {
  const fs::path& run = generated_run();
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(result.failures.empty()) << failures_text(result);
  const std::optional<JournalState> journal = parse_journal(read_file(journal_path(run)));
  ASSERT_TRUE(journal.has_value());
  EXPECT_EQ(statistic(result, "records"), journal->counts.records);
  EXPECT_GE(statistic(result, "shards"), 2U);
  EXPECT_EQ(statistic(result, "games_with_records"), stored_games(run).size());
  EXPECT_EQ(statistic(result, "journal_fallbacks"), journal->counts.fallbacks);
  EXPECT_EQ(statistic(result, "journal_fallback_max_nodes"), journal->counts.fallback_max_nodes);
}

TEST(DatagenCheck, FenLinesAtTheStride) {
  const fs::path& run = generated_run();
  std::string all;
  for (int shard = 0; fs::exists(shard_path(run, shard)); ++shard) {
    all += read_file(shard_path(run, shard));
  }
  const std::size_t records = all.size() / kRecordBytes;
  for (const std::uint64_t stride : {1, 7}) {
    std::ostringstream fens;
    const CheckResult result = check_run(run, stride, &fens);
    EXPECT_TRUE(result.failures.empty()) << failures_text(result);
    std::istringstream in(fens.str());
    std::size_t expected = 0;
    for (std::string line; std::getline(in, line); expected += stride) {
      Record record{};
      for (std::size_t b = 0; b < kRecordBytes; ++b) {
        record[b] = static_cast<std::uint8_t>(all[expected * kRecordBytes + b]);
      }
      EXPECT_EQ(line, "fen " + std::to_string(expected) + " " + decode(record)->fen);
    }
    EXPECT_EQ(expected, (records + stride - 1) / stride * stride) << "stride " << stride;
  }
}

// Synthetic runs: games written through the real ShardWriter from chosen positions, so that each
// test can break exactly one thing.

Record encode_fen(const std::string& fen, int score_white, Result result, std::uint64_t index) {
  const std::optional<Position> pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  const std::optional<Record> record =
      encode(*pos, {score_white, result, static_cast<std::uint16_t>(index)});
  EXPECT_TRUE(record.has_value()) << fen;
  return record.value_or(Record{});
}

struct SyntheticGame {
  std::uint64_t index;
  std::vector<Record> records;
};

// Quiet positions with increasing fullmove numbers.
const char* const kQuiet[] = {
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
};

SyntheticGame quiet_game(std::uint64_t index, Result result) {
  SyntheticGame game{index, {}};
  for (const char* fen : kQuiet) game.records.push_back(encode_fen(fen, 20, result, index));
  return game;
}

// Writes run.json for `games_total` games, then the games through ShardWriter.
fs::path write_synthetic(const fs::path& dir, const std::vector<SyntheticGame>& games,
                         std::uint64_t games_total, std::uint64_t shard_records = 1000) {
  const fs::path run = dir / "run";
  fs::create_directories(run);
  RunOptions options = test_options(run);
  options.games = games_total;
  options.shard_records = shard_records;
  write_file(run / "run.json", run_json(options));
  ShardWriter writer(run, JournalState{}, shard_records);
  for (const SyntheticGame& game : games) {
    GameOutput output;
    output.index = game.index;
    output.records = game.records;
    output.counts.games[static_cast<int>(GameStatus::kFinished)] = 1;
    output.counts.records = game.records.size();
    if (!output.records.empty() && writer.shard_full()) writer.roll();
    writer.add(output);
  }
  writer.checkpoint();
  return run;
}

TEST(DatagenCheck, PassesASyntheticRun) {
  TempDir dir;
  const fs::path run = write_synthetic(
      dir.path(), {quiet_game(0, Result::kWhiteWins), quiet_game(2, Result::kDraw)}, 3, 4);
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(result.failures.empty()) << failures_text(result);
  EXPECT_EQ(statistic(result, "records"), 8U);
  EXPECT_EQ(statistic(result, "shards"), 2U);
  EXPECT_EQ(statistic(result, "games_with_records"), 2U);
  EXPECT_EQ(statistic(result, "games_white_wins"), 1U);
  EXPECT_EQ(statistic(result, "games_draws"), 1U);
}

TEST(DatagenCheck, SideToMoveInCheck) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  // Black king on e8 checked by the queen on e2, black to move.
  game.records[1] = encode_fen("4k3/8/8/8/8/8/4Q3/4K3 b - - 0 3", 0, Result::kDraw, 0);
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "in check")) << failures_text(result);
}

TEST(DatagenCheck, MateScore) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  game.records[2] = encode_fen(kQuiet[2], kMate - 5, Result::kDraw, 0);
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "mate score")) << failures_text(result);
}

TEST(DatagenCheck, HalfmoveClockAbove99) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  game.records[3] = encode_fen("4k3/8/8/8/8/8/8/R3K3 w - - 100 4", 0, Result::kDraw, 0);
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "halfmove")) << failures_text(result);
}

// decode() accepts an en passant file with no capture behind it; from_fen drops it, so encoding
// the parsed position gives other bytes. The engine never writes such a record.
TEST(DatagenCheck, RecordThatDoesNotReencode) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  Record& record = game.records[1];
  record[24] = static_cast<std::uint8_t>(record[24] | (5 << 5));  // en passant file e (4) + 1
  ASSERT_TRUE(decode(record).has_value());
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "re-encode")) << failures_text(result);
}

TEST(DatagenCheck, ResultChangesWithinAGame) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  game.records[2] = encode_fen(kQuiet[2], 20, Result::kWhiteWins, 0);
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "result")) << failures_text(result);
}

TEST(DatagenCheck, FullmoveDecreasesWithinAGame) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  std::swap(game.records[0], game.records[3]);
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "fullmove")) << failures_text(result);
}

// Games 0 and 65,537 in one shard: the stored ids are 0 and 1, which rebuild to games 0 and 1,
// while the journal records game 65,537 as the shard's last.
TEST(DatagenCheck, GapOf65536GamesIsReported) {
  TempDir dir;
  const fs::path run = write_synthetic(
      dir.path(), {quiet_game(0, Result::kDraw), quiet_game(65537, Result::kDraw)}, 65538);
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "last game")) << failures_text(result);
}

// Ids that wrap from 65,535 to 0 are a continuation, not a gap.
TEST(DatagenCheck, IdWrapAroundIsNotAGap) {
  TempDir dir;
  const fs::path run = write_synthetic(
      dir.path(), {quiet_game(65534, Result::kDraw), quiet_game(65536, Result::kWhiteWins)}, 65537);
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(result.failures.empty()) << failures_text(result);
}

TEST(DatagenCheck, ShardLengthDiffersFromTheJournal) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(0, Result::kDraw)}, 1);
  {
    std::ofstream out(shard_path(run, 0), std::ios::binary | std::ios::app);
    out << "12345";
  }
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "length")) << failures_text(result);
}

TEST(DatagenCheck, ShardFileTheJournalDoesNotName) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(0, Result::kDraw)}, 1);
  write_file(shard_path(run, 1), "");
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "shard-0001.bin")) << failures_text(result);
}

TEST(DatagenCheck, RecordTotalDiffersFromTheJournal) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(0, Result::kDraw)}, 1);
  std::optional<JournalState> journal = parse_journal(read_file(journal_path(run)));
  ASSERT_TRUE(journal.has_value());
  journal->counts.records += 1;
  replace_file(journal_path(run), journal_text(*journal));
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "records")) << failures_text(result);
}

TEST(DatagenCheck, MissingOrBrokenRunFiles) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(0, Result::kDraw)}, 1);
  TempDir copy;
  copy_run(run, copy.path() / "a");
  fs::remove(copy.path() / "a" / "run.json");
  EXPECT_TRUE(has_failure(check_run(copy.path() / "a", 1, nullptr), "run.json"));
  copy_run(run, copy.path() / "b");
  write_file(journal_path(copy.path() / "b"), "datagen journal 2\n");
  EXPECT_TRUE(has_failure(check_run(copy.path() / "b", 1, nullptr), "journal"));
  // A journal of the format before the fallback counts names its version (D-032).
  copy_run(run, copy.path() / "c");
  std::string old = read_file(journal_path(copy.path() / "c"));
  old.replace(0, 17, "datagen journal 1");
  write_file(journal_path(copy.path() / "c"), old);
  EXPECT_TRUE(has_failure(check_run(copy.path() / "c", 1, nullptr), "format version 1"));
}

// Rewrites the journal of `run` through `change`.
template <typename Change>
void edit_journal(const fs::path& run, Change change) {
  std::optional<JournalState> journal = parse_journal(read_file(journal_path(run)));
  ASSERT_TRUE(journal.has_value());
  change(*journal);
  replace_file(journal_path(run), journal_text(*journal));
}

TEST(DatagenCheck, FirstIdDiffersFromTheJournalsFirstGame) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(3, Result::kDraw)}, 4);
  edit_journal(run, [](JournalState& j) { j.first_game = 2; });
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "first game 2")) << failures_text(result);
}

TEST(DatagenCheck, GameNotBelowTheJournalsNextGame) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(3, Result::kDraw)}, 4);
  edit_journal(run, [](JournalState& j) { j.next_game = 3; });
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "next game 3")) << failures_text(result);
}

TEST(DatagenCheck, ShardDoesNotFollowThePreviousShard) {
  TempDir dir;
  const fs::path run = write_synthetic(
      dir.path(), {quiet_game(0, Result::kDraw), quiet_game(1, Result::kDraw)}, 2, 4);
  // Shard 1 holds game 1; the journal is made to say that shard 0 ended at game 1 too.
  edit_journal(run, [](JournalState& j) { j.finished[0].last_game = 1; });
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "does not follow")) << failures_text(result);
}

TEST(DatagenCheck, RecordsWithoutAGameInTheJournal) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(0, Result::kDraw)}, 1);
  edit_journal(run, [](JournalState& j) {
    j.first_game.reset();
    j.last_game.reset();
  });
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "names no game")) << failures_text(result);
}

TEST(DatagenCheck, RecordThatDoesNotDecode) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  game.records[1][28] = 3;  // no such result
  ASSERT_FALSE(decode(game.records[1]).has_value());
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "does not decode")) << failures_text(result);
}

// An empty board decodes (the layout is valid) but is no position: there are no kings.
TEST(DatagenCheck, RecordThatIsNoPosition) {
  TempDir dir;
  SyntheticGame game = quiet_game(0, Result::kDraw);
  Record empty{};
  empty[28] = static_cast<std::uint8_t>(Result::kDraw);
  empty[29] = 5;
  ASSERT_TRUE(decode(empty).has_value());
  game.records[2] = empty;
  const CheckResult result = check_run(write_synthetic(dir.path(), {game}, 1), 1, nullptr);
  EXPECT_TRUE(has_failure(result, "refuses the FEN")) << failures_text(result);
}

TEST(DatagenCheck, OddShardNamesAreReported) {
  TempDir dir;
  const fs::path run = write_synthetic(dir.path(), {quiet_game(0, Result::kDraw)}, 1);
  write_file(run / "shard-99999999999.bin", "");
  write_file(run / "shard-1.bin", "");
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(has_failure(result, "shard-99999999999.bin")) << failures_text(result);
  EXPECT_TRUE(has_failure(result, "shard-1.bin")) << failures_text(result);
}

TEST(DatagenReplay, RefusesARunFileWithValuesTheRunWouldRefuse) {
  TempDir dir;
  const fs::path run = dir.path() / "run";
  fs::create_directories(run);
  RunOptions options = test_options(run);
  options.games = 0;
  write_file(run / "run.json", run_json(options));
  ASSERT_TRUE(parse_run_json(read_file(run / "run.json")).has_value());
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(replay_command({"--replay", run.string(), "--game", "0"}, out, err), 1);
  EXPECT_NE(err.str().find("games must be at least 1"), std::string::npos) << err.str();
}

TEST(DatagenCheck, DuplicateKeysWithinAShardAreCounted) {
  TempDir dir;
  // Two games with the same four positions in one shard: four duplicates.
  const fs::path run =
      write_synthetic(dir.path(), {quiet_game(0, Result::kDraw), quiet_game(1, Result::kDraw)}, 2);
  const CheckResult result = check_run(run, 1, nullptr);
  EXPECT_TRUE(result.failures.empty()) << failures_text(result);
  EXPECT_EQ(statistic(result, "duplicate_keys_within_shards"), 4U);
}

TEST(DatagenCheck, Command) {
  TempDir dir;
  const fs::path good = write_synthetic(dir.path() / "good", {quiet_game(0, Result::kDraw)}, 1);
  SyntheticGame broken = quiet_game(0, Result::kDraw);
  broken.records[1] = encode_fen("4k3/8/8/8/8/8/4Q3/4K3 b - - 0 3", 0, Result::kDraw, 0);
  const fs::path bad = write_synthetic(dir.path() / "bad", {broken}, 1);
  std::ostringstream out;
  std::ostringstream err;
  EXPECT_EQ(datacheck_command({good.string()}, out, err), 0) << err.str();
  EXPECT_NE(out.str().find("datacheck: pass"), std::string::npos) << out.str();
  out.str("");
  EXPECT_EQ(datacheck_command({good.string(), "--fens", "2"}, out, err), 0);
  EXPECT_NE(out.str().find("fen 0 "), std::string::npos);
  EXPECT_NE(out.str().find("fen 2 "), std::string::npos);
  EXPECT_EQ(out.str().find("fen 1 "), std::string::npos);
  out.str("");
  EXPECT_EQ(datacheck_command({bad.string()}, out, err), 1);
  EXPECT_NE(out.str().find("FAIL "), std::string::npos) << out.str();
  EXPECT_NE(out.str().find("datacheck: fail 1"), std::string::npos) << out.str();
  EXPECT_EQ(datacheck_command({}, out, err), 2);
  EXPECT_EQ(datacheck_command({good.string(), "--fens", "0"}, out, err), 2);
  EXPECT_EQ(datacheck_command({good.string(), "--other"}, out, err), 2);
}

}  // namespace
}  // namespace engine::datagen
