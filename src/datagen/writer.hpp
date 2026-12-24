// From finished selfplay games to bytes on disk: the conversion of each kept position to a record
// (INV-D2), shard files, and the journal that makes a run resumable after a stop or a crash.
//
// A run directory holds shard-0000.bin, shard-0001.bin, ... (32-byte records, format.hpp), the
// journal, and the run file and log written by run.hpp. The journal names how many bytes of the
// current shard are complete and which game comes next. Bytes past that length are partial output
// of an interrupted run; resuming truncates them and plays those games again, which gives the same
// bytes because a game depends only on its index (D-030).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "board/position.hpp"
#include "datagen/filter.hpp"
#include "datagen/format.hpp"
#include "datagen/game.hpp"

namespace engine::datagen {

// A search score from the side to move, converted to White's side as records store it (INV-D2).
// The only place in data generation where the perspective changes (spec MUT-12 names this file).
int white_score(Color side_to_move, int score);

inline constexpr int kTerminationCount = static_cast<int>(Termination::kMoveCap) + 1;
inline constexpr int kGameStatusCount = static_cast<int>(GameStatus::kOpeningRejected) + 1;

// Totals over a run, kept in the journal so that they survive a resume.
struct Counts {
  // Games by status.
  std::array<std::uint64_t, kGameStatusCount> games{};
  // Finished games by termination.
  std::array<std::uint64_t, kTerminationCount> terminations{};
  // Searched positions of every game played, move-capped games included: the cost of the run.
  std::uint64_t positions = 0;
  // Depth-1 fallback searches over the same positions, and the largest node count of one (D-032).
  // The maximum is merged as a maximum, not summed.
  std::uint64_t fallbacks = 0;
  std::uint64_t fallback_max_nodes = 0;
  // Filter verdicts of the searched positions of finished games, the games that are written.
  std::array<std::uint64_t, kVerdictCount> verdicts{};
  std::uint64_t records = 0;

  void add(const Counts& other);
  bool operator==(const Counts&) const = default;
};

// What one game contributes to the run.
struct GameOutput {
  std::uint64_t index = 0;
  // In ply order. Empty unless the game finished and kept a position.
  std::vector<Record> records;
  Counts counts;
};

// The record of a kept position: `score` is the search score from the side to move, `result` the
// game's result from White. Throws std::logic_error if encode() refuses the position, which a
// selfplay game cannot produce: games end at halfmove clock 100 (D-030) and the record holds up to
// 127, and the move cap keeps the fullmove number below 255. Refusing loudly instead of dropping
// the position keeps a broken invariant from going unnoticed in a long run.
Record encode_kept(const Position& pos, int score, Result result, std::uint64_t game_index);

// Replays the game's moves from the start position and encodes every kept position. Only a
// finished game writes records: a move-capped game is dropped whole, and a game whose openings
// were all rejected has no positions. Throws as encode_kept does.
GameOutput game_output(const GameRecord& game);

// A shard that is complete: the run moved on to the next one.
struct ShardSummary {
  int shard = 0;
  std::uint64_t bytes = 0;
  // Indices of the first and last game with records in the shard.
  std::uint64_t first_game = 0;
  std::uint64_t last_game = 0;

  bool operator==(const ShardSummary&) const = default;
};

// The journal's contents: everything a resume needs besides the run file.
struct JournalState {
  // The shard being written and its complete length in bytes.
  int shard = 0;
  std::uint64_t shard_bytes = 0;
  // Every game with a lower index has been written (or wrote nothing).
  std::uint64_t next_game = 0;
  // First and last game with records in the current shard, if it has any.
  std::optional<std::uint64_t> first_game;
  std::optional<std::uint64_t> last_game;
  std::vector<ShardSummary> finished;
  Counts counts;

  bool operator==(const JournalState&) const = default;
};

std::string journal_text(const JournalState& state);
// True if `text` is a journal of format version 1, written before the fallback counts (D-032), so
// that its refusal can name the reason.
bool is_journal_version_one(std::string_view text);
// nullopt if the text is not a complete journal as journal_text writes it.
std::optional<JournalState> parse_journal(std::string_view text);

std::filesystem::path shard_path(const std::filesystem::path& dir, int shard);
std::filesystem::path journal_path(const std::filesystem::path& dir);

// Writes `text` to `path` so that the file holds either its old contents or all of `text`, even
// after a crash: a temporary file in the same directory is written and synced, then renamed over
// the target, and the directory is synced so the rename itself is durable. Throws on failure.
void replace_file(const std::filesystem::path& path, std::string_view text);

// Called by the writer right after each step that a crash could interrupt, with the step's name:
// "data-written" (buffered records handed to the file), "data-synced" (the shard's data durable),
// "journal-replaced". Each call sits inside the function that does the step, so a test that
// records the names sees the real order of the steps, and a test that throws from "data-synced"
// simulates a crash after the data is durable and before the journal names it. A throw cannot
// show a missing sync (written bytes stay visible to the process), which is why the order itself
// is checked.
using FaultHook = std::function<void(std::string_view point)>;

// Appends games to the shards of a run directory and keeps the journal. Not thread safe: one
// thread (the run's writer) owns it.
class ShardWriter {
 public:
  // Starts from `state`, read from the journal or the initial state of a new run. Checks that every
  // finished shard has its recorded length and that the current shard holds at least
  // state.shard_bytes bytes, truncates the current shard to that length (creating it if the run is
  // new) and removes shard files after it, which only an interrupted rollover leaves. Throws if a
  // check fails or on any I/O error.
  ShardWriter(std::filesystem::path dir, JournalState state, std::uint64_t shard_records,
              FaultHook fault = {});
  ShardWriter(const ShardWriter&) = delete;
  ShardWriter& operator=(const ShardWriter&) = delete;
  // Closes the shard without writing buffered records: anything after the last checkpoint is lost,
  // as in a crash, and a resume plays those games again.
  ~ShardWriter();

  // Buffers the game's records and counts. Games must come in increasing index order.
  void add(const GameOutput& game);
  // The current shard holds at least the target number of records. The run rolls over before the
  // next game with records, so no game spans two shards.
  bool shard_full() const;
  // Checkpoints, closes the current shard, starts the next one and checkpoints again.
  void roll();
  // Writes the buffered records, makes the shard durable, then replaces the journal. Data first:
  // the journal never names bytes that are not on disk.
  void checkpoint();

  // Includes games added since the last checkpoint; the journal holds this state as of the last
  // checkpoint.
  const JournalState& state() const { return state_; }

 private:
  void open_current(bool create);
  void write_buffer();
  void sync_data();
  void write_journal();
  void close_current();

  std::filesystem::path dir_;
  JournalState state_;
  std::uint64_t shard_records_;
  FaultHook fault_;
  int fd_ = -1;
  // Records added since they were last written to the file.
  std::vector<std::uint8_t> buffer_;
};

}  // namespace engine::datagen
