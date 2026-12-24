// Datagen writer (src/datagen/writer.hpp): records of a game are from White (INV-D2, spec MUT-12),
// only finished games are written, the journal round trips, shards roll over between games, and a
// crash between the data sync and the journal loses nothing that a resume cannot replay.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "board/position.hpp"
#include "datagen/filter.hpp"
#include "datagen/format.hpp"
#include "datagen/game.hpp"
#include "datagen/writer.hpp"
#include "search/score.hpp"
#include "search/tt.hpp"

namespace engine::datagen {
namespace {

namespace fs = std::filesystem;

// R, B and the other values are test values, not the pilot's (D-030).
GameSettings test_settings(std::uint64_t nodes) {
  GameSettings settings{};
  settings.evaluator = Evaluator::kHce;
  settings.nodes = nodes;
  settings.depth = kMaxDepth;
  settings.random_plies = 8;
  settings.balance_bound = 300;
  settings.opening_attempts = 10;
  settings.max_fullmove = 254;
  settings.win = {1000, 4, false};
  settings.filter = {8};
  return settings;
}

GameRecord play(std::uint64_t run_seed, std::uint64_t index, const GameSettings& settings) {
  TranspositionTable tt(1);
  return play_game(run_seed, index, settings, tt);
}

// A fresh directory under the system temporary directory, removed when the test ends.
class TempDir {
 public:
  TempDir() {
    std::random_device device;
    path_ = fs::temp_directory_path() /
            ("nnue-datagen-writer-" + std::to_string(device()) + "-" + std::to_string(device()));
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

// Every shard of a run directory, concatenated in shard order.
std::string all_shards(const fs::path& dir) {
  std::string bytes;
  for (int shard = 0; fs::exists(shard_path(dir, shard)); ++shard) {
    bytes += read_file(shard_path(dir, shard));
  }
  return bytes;
}

TEST(DatagenWriter, WhiteScore) {
  EXPECT_EQ(white_score(Color::WHITE, 37), 37);
  EXPECT_EQ(white_score(Color::WHITE, -120), -120);
  EXPECT_EQ(white_score(Color::BLACK, 37), -37);
  EXPECT_EQ(white_score(Color::BLACK, -120), 120);
  EXPECT_EQ(white_score(Color::BLACK, 0), 0);
}

// A finished, decisive game with kept positions for both sides to move and a non-zero score among
// the black-to-move ones, so that a wrong perspective of score or result changes some record.
struct DecisiveGame {
  GameRecord game;
  bool found = false;
};

DecisiveGame find_decisive_game(const GameSettings& settings) {
  for (std::uint64_t index = 0; index < 40; ++index) {
    GameRecord game = play(20261224, index, settings);
    if (game.status != GameStatus::kFinished || game.ending->result == Result::kDraw) continue;
    bool black_nonzero = false;
    bool white_kept = false;
    Position pos = Position::startpos();
    for (const Ply& ply : game.plies) {
      if (ply.verdict == Verdict::kKept) {
        if (pos.side_to_move() == Color::BLACK && ply.score != 0) black_nonzero = true;
        if (pos.side_to_move() == Color::WHITE) white_kept = true;
      }
      pos.make(ply.move);
    }
    if (black_nonzero && white_kept) return {std::move(game), true};
  }
  return {};
}

// INV-D2: every record holds the position before the move, the search score converted to White,
// the game's result from White, and the low 16 bits of the game index. Kills spec MUT-12 (score
// stored from the side to move) and the result stored from the side to move.
TEST(DatagenWriter, RecordsOfAGameAreFromWhite) {
  const DecisiveGame decisive = find_decisive_game(test_settings(300));
  ASSERT_TRUE(decisive.found) << "no decisive game among the first 40";
  const GameRecord& game = decisive.game;
  const GameOutput output = game_output(game);
  EXPECT_EQ(output.index, game.index);

  Position pos = Position::startpos();
  std::size_t next = 0;
  int black_records = 0;
  for (const Ply& ply : game.plies) {
    if (ply.verdict == Verdict::kKept) {
      ASSERT_LT(next, output.records.size());
      const std::optional<DecodedRecord> decoded = decode(output.records[next]);
      ASSERT_TRUE(decoded.has_value());
      EXPECT_EQ(decoded->fen, pos.fen());
      const int expected = pos.side_to_move() == Color::WHITE ? ply.score : -ply.score;
      EXPECT_EQ(decoded->labels.score_white, expected) << pos.fen();
      EXPECT_EQ(decoded->labels.result, game.ending->result) << pos.fen();
      EXPECT_EQ(decoded->labels.game_id, static_cast<std::uint16_t>(game.index));
      if (pos.side_to_move() == Color::BLACK) ++black_records;
      ++next;
    }
    pos.make(ply.move);
  }
  EXPECT_EQ(next, output.records.size());
  EXPECT_GT(black_records, 0);
}

TEST(DatagenWriter, CountsOfAFinishedGame) {
  const GameRecord game = play(20261224, 3, test_settings(300));
  ASSERT_EQ(game.status, GameStatus::kFinished);
  const GameOutput output = game_output(game);
  Counts expected;
  expected.games[static_cast<int>(GameStatus::kFinished)] = 1;
  expected.terminations[static_cast<int>(game.ending->termination)] = 1;
  for (const Ply& ply : game.plies) {
    if (ply.random) continue;
    ++expected.positions;
    ++expected.verdicts[static_cast<int>(ply.verdict)];
    if (ply.fallback_nodes > 0) {
      ++expected.fallbacks;
      expected.fallback_max_nodes = std::max(expected.fallback_max_nodes, ply.fallback_nodes);
    }
  }
  expected.records = expected.verdicts[static_cast<int>(Verdict::kKept)];
  EXPECT_EQ(output.counts, expected);
  EXPECT_EQ(output.records.size(), expected.records);
  EXPECT_GT(expected.records, 0U);
}

TEST(DatagenWriter, MoveCappedGameWritesNothing) {
  GameSettings settings = test_settings(200);
  settings.max_fullmove = 12;
  const GameRecord game = play(20261224, 0, settings);
  ASSERT_EQ(game.status, GameStatus::kMoveCap);
  const GameOutput output = game_output(game);
  EXPECT_TRUE(output.records.empty());
  EXPECT_EQ(output.counts.games[static_cast<int>(GameStatus::kMoveCap)], 1U);
  EXPECT_EQ(output.counts.records, 0U);
  // Its searches still cost time, and are counted.
  EXPECT_GT(output.counts.positions, 0U);
  EXPECT_EQ(output.counts.verdicts, (std::array<std::uint64_t, kVerdictCount>{}));
}

TEST(DatagenWriter, RejectedOpeningWritesNothing) {
  GameRecord game;
  game.index = 5;
  game.status = GameStatus::kOpeningRejected;
  game.opening_attempts = 3;
  const GameOutput output = game_output(game);
  EXPECT_TRUE(output.records.empty());
  Counts expected;
  expected.games[static_cast<int>(GameStatus::kOpeningRejected)] = 1;
  EXPECT_EQ(output.counts, expected);
}

// Fallbacks are a cost, counted over every game played like positions, so a capped game counts
// them too; the largest node count is a maximum over games, not a sum (D-032).
TEST(DatagenWriter, FallbackCounts) {
  GameRecord finished;
  finished.status = GameStatus::kFinished;
  finished.ending = Ending{Termination::kRepetition, Result::kDraw};
  GameRecord capped;
  capped.status = GameStatus::kMoveCap;
  capped.ending = Ending{Termination::kMoveCap, Result::kDraw};
  // game_output plays a finished game's moves to encode its records, so the moves are a legal line
  // (knights out and back); the verdicts are made up, and none is kept.
  Position pos = Position::startpos();
  std::vector<Move> line;
  for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
    const std::optional<Move> move = pos.parse_uci(uci);
    ASSERT_TRUE(move.has_value()) << uci;
    line.push_back(*move);
    pos.make(*move);
  }
  finished.plies = {Ply{line[0], true, 0, 0, 0, Verdict::kEarlyPly, 0},
                    Ply{line[1], false, 0, 0, 900, Verdict::kNoDepth, 7000},
                    Ply{line[2], false, 10, 3, 900, Verdict::kInCheck, 0},
                    Ply{line[3], false, 0, 0, 900, Verdict::kNoDepth, 6000}};
  capped.plies = {Ply{line[0], false, 0, 0, 900, Verdict::kNoDepth, 15000}};
  Counts total = game_output(finished).counts;
  EXPECT_EQ(total.positions, 3U);
  EXPECT_EQ(total.fallbacks, 2U);
  EXPECT_EQ(total.fallback_max_nodes, 7000U);
  const Counts from_capped = game_output(capped).counts;
  EXPECT_EQ(from_capped.fallbacks, 1U);
  EXPECT_EQ(from_capped.fallback_max_nodes, 15000U);
  total.add(from_capped);
  EXPECT_EQ(total.fallbacks, 3U);
  EXPECT_EQ(total.fallback_max_nodes, 15000U);
  // add() keeps the larger maximum in either order.
  Counts other = from_capped;
  other.add(game_output(finished).counts);
  EXPECT_EQ(other.fallback_max_nodes, 15000U);
}

// encode() refuses a halfmove clock above 127. Selfplay never gets there (games end at 100), and
// the writer must say so loudly rather than drop the position or write a wrong record.
TEST(DatagenWriter, EncodeRefusalIsAnError) {
  const std::optional<Position> pos = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 130 90");
  ASSERT_TRUE(pos.has_value());
  EXPECT_THROW((void)encode_kept(*pos, 50, Result::kWhiteWins, 1), std::logic_error);
  const std::optional<Position> fine = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 99 90");
  ASSERT_TRUE(fine.has_value());
  const Record record = encode_kept(*fine, 50, Result::kWhiteWins, 70000);
  const std::optional<DecodedRecord> decoded = decode(record);
  ASSERT_TRUE(decoded.has_value());
  EXPECT_EQ(decoded->fen, fine->fen());
  EXPECT_EQ(decoded->labels.game_id, static_cast<std::uint16_t>(70000 - 65536));
}

JournalState sample_state() {
  JournalState state;
  state.shard = 2;
  state.shard_bytes = 3200;
  state.next_game = 1234;
  state.first_game = 1200;
  state.last_game = 1233;
  state.finished = {{0, 32000, 0, 600}, {1, 32064, 601, 1199}};
  for (int i = 0; i < kGameStatusCount; ++i) state.counts.games[i] = 10 + i;
  for (int i = 0; i < kTerminationCount; ++i) state.counts.terminations[i] = 100 + i;
  for (int i = 0; i < kVerdictCount; ++i) state.counts.verdicts[i] = 1000 + i;
  state.counts.positions = 99999;
  state.counts.fallbacks = 12;
  state.counts.fallback_max_nodes = 15404;
  state.counts.records = 1000;
  return state;
}

TEST(DatagenJournal, RoundTrip) {
  const JournalState state = sample_state();
  const std::optional<JournalState> parsed = parse_journal(journal_text(state));
  ASSERT_TRUE(parsed.has_value());
  EXPECT_EQ(*parsed, state);

  JournalState empty;
  const std::optional<JournalState> parsed_empty = parse_journal(journal_text(empty));
  ASSERT_TRUE(parsed_empty.has_value());
  EXPECT_EQ(*parsed_empty, empty);
}

TEST(DatagenJournal, RejectsIncompleteText) {
  const std::string text = journal_text(sample_state());
  EXPECT_FALSE(parse_journal("").has_value());
  // Every proper prefix that ends at a line break lacks the end marker or a field.
  for (std::size_t at = text.find('\n'); at + 1 < text.size(); at = text.find('\n', at + 1)) {
    EXPECT_FALSE(parse_journal(std::string_view(text).substr(0, at + 1)).has_value()) << at;
  }
  std::string bad = text;
  bad.replace(bad.find("next_game 1234"), 14, "next_game 12x4");
  EXPECT_FALSE(parse_journal(bad).has_value());
}

// Version 2 added the fallback counts (D-032). A version-1 journal is refused, also with the new
// lines added under the old header.
TEST(DatagenJournal, RefusesVersionOne) {
  const std::string text = journal_text(sample_state());
  ASSERT_EQ(text.rfind("datagen journal 2\n", 0), 0U);
  std::string old = text;
  old.replace(0, 17, "datagen journal 1");
  EXPECT_FALSE(parse_journal(old).has_value());
  std::string without = old;
  for (const char* line : {"fallbacks 12\n", "fallback_max_nodes 15404\n"}) {
    without.erase(without.find(line), std::string_view(line).size());
  }
  EXPECT_FALSE(parse_journal(without).has_value());
}

// A game whose records are distinct made-up bytes; the writer does not look inside records.
GameOutput fake_game(std::uint64_t index, int records) {
  GameOutput game;
  game.index = index;
  for (int i = 0; i < records; ++i) {
    Record record{};
    for (std::size_t b = 0; b < record.size(); ++b) {
      record[b] = static_cast<std::uint8_t>(index * 31 + static_cast<std::uint64_t>(i) * 7 + b);
    }
    game.records.push_back(record);
  }
  game.counts.games[static_cast<int>(GameStatus::kFinished)] = 1;
  game.counts.records = static_cast<std::uint64_t>(records);
  return game;
}

std::string bytes_of(const std::vector<GameOutput>& games) {
  std::string bytes;
  for (const GameOutput& game : games) {
    for (const Record& record : game.records) bytes.append(record.begin(), record.end());
  }
  return bytes;
}

std::vector<GameOutput> fake_games() {
  // Index 2 has no records: a game whose positions were all filtered.
  return {fake_game(0, 3), fake_game(1, 2), fake_game(2, 0),
          fake_game(3, 4), fake_game(4, 1), fake_game(5, 2)};
}

JournalState read_journal(const fs::path& dir) {
  const std::optional<JournalState> state = parse_journal(read_file(journal_path(dir)));
  EXPECT_TRUE(state.has_value());
  return state.value_or(JournalState{});
}

TEST(DatagenShardWriter, WritesGamesAndJournal) {
  TempDir dir;
  const std::vector<GameOutput> games = fake_games();
  {
    ShardWriter writer(dir.path(), JournalState{}, 1000);
    for (const GameOutput& game : games) writer.add(game);
    writer.checkpoint();
  }
  EXPECT_EQ(read_file(shard_path(dir.path(), 0)), bytes_of(games));
  const JournalState state = read_journal(dir.path());
  EXPECT_EQ(state.shard, 0);
  EXPECT_EQ(state.shard_bytes, 12U * 32U);
  EXPECT_EQ(state.next_game, 6U);
  EXPECT_EQ(state.first_game, 0U);
  EXPECT_EQ(state.last_game, 5U);
  EXPECT_EQ(state.counts.records, 12U);
  EXPECT_EQ(state.counts.games[static_cast<int>(GameStatus::kFinished)], 6U);
}

// Without a checkpoint nothing reaches the journal, and the destructor writes nothing either: what
// a crash would leave.
TEST(DatagenShardWriter, NothingPastTheLastCheckpoint) {
  TempDir dir;
  {
    ShardWriter writer(dir.path(), JournalState{}, 1000);
    writer.add(fake_game(0, 3));
    writer.checkpoint();
    writer.add(fake_game(1, 2));
  }
  EXPECT_EQ(read_file(shard_path(dir.path(), 0)), bytes_of({fake_game(0, 3)}));
  EXPECT_EQ(read_journal(dir.path()).next_game, 1U);
}

// The shard rolls over before the next game with records once it holds the target; no game spans
// two shards.
TEST(DatagenShardWriter, RollsOverBetweenGames) {
  TempDir dir;
  const std::vector<GameOutput> games = fake_games();
  {
    ShardWriter writer(dir.path(), JournalState{}, 4);
    for (const GameOutput& game : games) {
      if (!game.records.empty() && writer.shard_full()) writer.roll();
      writer.add(game);
    }
    writer.checkpoint();
  }
  // Games 0 and 1 (5 records) fill shard 0; game 2 has none; 3 (4 records) fills shard 1; 4 and 5
  // go to shard 2.
  EXPECT_EQ(read_file(shard_path(dir.path(), 0)), bytes_of({games[0], games[1]}));
  EXPECT_EQ(read_file(shard_path(dir.path(), 1)), bytes_of({games[3]}));
  EXPECT_EQ(read_file(shard_path(dir.path(), 2)), bytes_of({games[4], games[5]}));
  EXPECT_FALSE(fs::exists(shard_path(dir.path(), 3)));
  const JournalState state = read_journal(dir.path());
  EXPECT_EQ(state.shard, 2);
  EXPECT_EQ(state.first_game, 4U);
  ASSERT_EQ(state.finished.size(), 2U);
  EXPECT_EQ(state.finished[0], (ShardSummary{0, 5 * 32, 0, 1}));
  // Game 2 wrote nothing, so shard 1 starts at game 3.
  EXPECT_EQ(state.finished[1], (ShardSummary{1, 4 * 32, 3, 3}));
}

struct SimulatedCrash : std::runtime_error {
  SimulatedCrash() : std::runtime_error("simulated crash") {}
};

// A crash after the data of a checkpoint is durable and before the journal is replaced. The
// journal still names the previous checkpoint, so a resume truncates the newer bytes and the games
// are written again. If the journal were written before the data, it would name bytes that never
// reached the file, and the resume would refuse or produce other bytes.
TEST(DatagenShardWriter, CrashBetweenDataAndJournal) {
  const std::vector<GameOutput> games = fake_games();
  TempDir clean;
  {
    ShardWriter writer(clean.path(), JournalState{}, 1000);
    for (const GameOutput& game : games) writer.add(game);
    writer.checkpoint();
  }

  TempDir crashed;
  bool armed = false;
  const FaultHook fault = [&armed](std::string_view point) {
    if (armed && point == "data-synced") throw SimulatedCrash();
  };
  {
    ShardWriter writer(crashed.path(), JournalState{}, 1000, fault);
    for (int i = 0; i < 3; ++i) writer.add(games[i]);
    writer.checkpoint();
    for (int i = 3; i < 6; ++i) writer.add(games[i]);
    armed = true;
    EXPECT_THROW(writer.checkpoint(), SimulatedCrash);
  }
  const JournalState state = read_journal(crashed.path());
  EXPECT_EQ(state.next_game, 3U);
  {
    ShardWriter writer(crashed.path(), state, 1000);
    for (std::uint64_t i = state.next_game; i < games.size(); ++i) writer.add(games[i]);
    writer.checkpoint();
  }
  EXPECT_EQ(all_shards(crashed.path()), all_shards(clean.path()));
  EXPECT_EQ(read_journal(crashed.path()), read_journal(clean.path()));
}

// Bytes past the journal's length are partial output and are cut on resume.
TEST(DatagenShardWriter, ResumeTruncatesBytesPastTheJournal) {
  TempDir dir;
  {
    ShardWriter writer(dir.path(), JournalState{}, 1000);
    writer.add(fake_game(0, 3));
    writer.checkpoint();
  }
  {
    std::ofstream out(shard_path(dir.path(), 0), std::ios::binary | std::ios::app);
    out << "partial record bytes";
  }
  {
    ShardWriter writer(dir.path(), read_journal(dir.path()), 1000);
    writer.add(fake_game(1, 2));
    writer.checkpoint();
  }
  EXPECT_EQ(read_file(shard_path(dir.path(), 0)), bytes_of({fake_game(0, 3), fake_game(1, 2)}));
}

// A rollover interrupted after the new shard was created and before the journal named it.
TEST(DatagenShardWriter, ResumeRemovesShardsAfterTheJournal) {
  TempDir dir;
  {
    ShardWriter writer(dir.path(), JournalState{}, 1000);
    writer.add(fake_game(0, 3));
    writer.checkpoint();
  }
  {
    std::ofstream out(shard_path(dir.path(), 1), std::ios::binary);
  }
  {
    ShardWriter writer(dir.path(), read_journal(dir.path()), 1000);
  }
  EXPECT_FALSE(fs::exists(shard_path(dir.path(), 1)));
  EXPECT_EQ(read_file(shard_path(dir.path(), 0)), bytes_of({fake_game(0, 3)}));
}

TEST(DatagenShardWriter, ResumeRefusesAShardShorterThanTheJournal) {
  TempDir dir;
  {
    ShardWriter writer(dir.path(), JournalState{}, 1000);
    writer.add(fake_game(0, 3));
    writer.checkpoint();
  }
  fs::resize_file(shard_path(dir.path(), 0), 64);
  EXPECT_THROW(ShardWriter(dir.path(), read_journal(dir.path()), 1000), std::runtime_error);
}

TEST(DatagenShardWriter, ResumeRefusesAFinishedShardOfTheWrongLength) {
  TempDir dir;
  {
    ShardWriter writer(dir.path(), JournalState{}, 2);
    writer.add(fake_game(0, 3));
    writer.roll();
    writer.add(fake_game(1, 1));
    writer.checkpoint();
  }
  {
    std::ofstream out(shard_path(dir.path(), 0), std::ios::binary | std::ios::app);
    out << "x";
  }
  EXPECT_THROW(ShardWriter(dir.path(), read_journal(dir.path()), 2), std::runtime_error);
}

// The steps of a checkpoint in order: records written to the shard, the shard synced, then the
// journal replaced. A crash simulated by a throw cannot show a missing or late sync (the written
// bytes stay visible to the process), so the order is checked directly.
TEST(DatagenShardWriter, CheckpointWritesThenSyncsThenReplacesTheJournal) {
  TempDir dir;
  std::vector<std::string> steps;
  const FaultHook record = [&steps](std::string_view point) { steps.emplace_back(point); };
  ShardWriter writer(dir.path(), JournalState{}, 2, record);
  writer.add(fake_game(0, 3));
  writer.checkpoint();
  const std::vector<std::string> checkpoint = {"data-written", "data-synced", "journal-replaced"};
  EXPECT_EQ(steps, checkpoint);
  // A rollover is two checkpoints: the old shard's, then the new shard's.
  steps.clear();
  writer.add(fake_game(1, 1));
  writer.roll();
  std::vector<std::string> both = checkpoint;
  both.insert(both.end(), checkpoint.begin(), checkpoint.end());
  EXPECT_EQ(steps, both);
}

TEST(DatagenShardWriter, ReplaceFile) {
  TempDir dir;
  const fs::path path = dir.path() / "file";
  replace_file(path, "first");
  EXPECT_EQ(read_file(path), "first");
  replace_file(path, "second, longer");
  EXPECT_EQ(read_file(path), "second, longer");
  // No temporary file is left behind.
  int files = 0;
  for ([[maybe_unused]] const auto& entry : fs::directory_iterator(dir.path())) ++files;
  EXPECT_EQ(files, 1);
}

}  // namespace
}  // namespace engine::datagen
