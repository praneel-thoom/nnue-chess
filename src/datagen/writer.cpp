#include "datagen/writer.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace engine::datagen {
namespace {

namespace fs = std::filesystem;

// Buffered records are written to the file once they pass this size, so that memory stays bounded
// between checkpoints. Writing is not syncing: only a checkpoint makes bytes durable and names them
// in the journal.
constexpr std::size_t kBufferBytes = std::size_t{1} << 20;

[[noreturn]] void fail(const std::string& what, const fs::path& path) {
  throw std::runtime_error(what + " " + path.string() + ": " + std::strerror(errno));
}

// Makes the file's data durable. On macOS fsync only hands the data to the drive, which may keep it
// in a volatile cache and lose it on power loss; F_FULLFSYNC asks the drive to flush that cache
// too. Some file systems do not support it, and then fsync is the best available.
void full_sync(int fd, const fs::path& path) {
#ifdef F_FULLFSYNC
  if (::fcntl(fd, F_FULLFSYNC) == 0) return;
#endif
  if (::fsync(fd) != 0) fail("cannot sync", path);
}

void write_all(int fd, const std::uint8_t* data, std::size_t size, const fs::path& path) {
  while (size > 0) {
    const ssize_t n = ::write(fd, data, size);
    if (n < 0) {
      if (errno == EINTR) continue;
      fail("cannot write", path);
    }
    data += n;
    size -= static_cast<std::size_t>(n);
  }
}

// A rename is an entry in the directory, so the directory itself must be synced for the rename to
// survive a crash.
void sync_directory(const fs::path& dir) {
  const int fd = ::open(dir.c_str(), O_RDONLY);
  if (fd < 0) fail("cannot open directory", dir);
  // F_FULLFSYNC is refused on a directory on some systems; plain fsync orders the entry update.
  const int status = ::fsync(fd);
  ::close(fd);
  if (status != 0) fail("cannot sync directory", dir);
}

std::uint64_t size_of(const fs::path& path) {
  std::error_code error;
  const std::uintmax_t size = fs::file_size(path, error);
  if (error) throw std::runtime_error("cannot read the size of " + path.string());
  return size;
}

// Lines of the journal. Every count is listed by name, so a journal stays readable by hand.
void put(std::string& text, const std::string& key, std::uint64_t value) {
  text += key + " " + std::to_string(value) + "\n";
}

bool parse_u64(std::string_view text, std::uint64_t& value) {
  if (text.empty()) return false;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc() && end == text.data() + text.size();
}

std::vector<std::string_view> split(std::string_view line) {
  std::vector<std::string_view> words;
  while (!line.empty()) {
    const std::size_t space = line.find(' ');
    words.push_back(line.substr(0, space));
    if (space == std::string_view::npos) break;
    line.remove_prefix(space + 1);
  }
  return words;
}

// Version 2 adds the fallback counts (D-032); a version-1 journal is refused.
constexpr std::string_view kJournalHeader = "datagen journal 2";

}  // namespace

int white_score(Color side_to_move, int score) {
  return side_to_move == Color::WHITE ? score : -score;
}

void Counts::add(const Counts& other) {
  for (std::size_t i = 0; i < games.size(); ++i) games[i] += other.games[i];
  for (std::size_t i = 0; i < terminations.size(); ++i) terminations[i] += other.terminations[i];
  for (std::size_t i = 0; i < verdicts.size(); ++i) verdicts[i] += other.verdicts[i];
  positions += other.positions;
  fallbacks += other.fallbacks;
  fallback_max_nodes = std::max(fallback_max_nodes, other.fallback_max_nodes);
  records += other.records;
}

Record encode_kept(const Position& pos, int score, Result result, std::uint64_t game_index) {
  // The game id is the low 16 bits of the index (format.hpp); the loader rebuilds the full index
  // from the shard's first game, since games are written in increasing index order.
  const Labels labels{white_score(pos.side_to_move(), score), result,
                      static_cast<std::uint16_t>(game_index)};
  const std::optional<Record> record = encode(pos, labels);
  if (!record) {
    throw std::logic_error("game " + std::to_string(game_index) +
                           ": a kept position does not fit the record: " + pos.fen() + " score " +
                           std::to_string(labels.score_white));
  }
  return *record;
}

GameOutput game_output(const GameRecord& game) {
  GameOutput output;
  output.index = game.index;
  output.counts.games[static_cast<int>(game.status)] = 1;
  for (const Ply& ply : game.plies) {
    if (ply.random) continue;
    ++output.counts.positions;
    if (ply.fallback_nodes > 0) {
      ++output.counts.fallbacks;
      output.counts.fallback_max_nodes =
          std::max(output.counts.fallback_max_nodes, ply.fallback_nodes);
    }
  }
  if (game.status != GameStatus::kFinished) return output;

  output.counts.terminations[static_cast<int>(game.ending->termination)] = 1;
  Position pos = Position::startpos();
  for (const Ply& ply : game.plies) {
    if (!ply.random) {
      ++output.counts.verdicts[static_cast<int>(ply.verdict)];
      if (ply.verdict == Verdict::kKept) {
        output.records.push_back(encode_kept(pos, ply.score, game.ending->result, game.index));
      }
    }
    pos.make(ply.move);
  }
  output.counts.records = output.records.size();
  return output;
}

bool is_journal_version_one(std::string_view text) {
  return text.substr(0, 18) == "datagen journal 1\n";
}

std::string journal_text(const JournalState& state) {
  std::string text = std::string(kJournalHeader) + "\n";
  put(text, "shard", static_cast<std::uint64_t>(state.shard));
  put(text, "shard_bytes", state.shard_bytes);
  put(text, "next_game", state.next_game);
  text += "first_game " + (state.first_game ? std::to_string(*state.first_game) : "-") + "\n";
  text += "last_game " + (state.last_game ? std::to_string(*state.last_game) : "-") + "\n";
  for (const ShardSummary& s : state.finished) {
    text += "finished " + std::to_string(s.shard) + " " + std::to_string(s.bytes) + " " +
            std::to_string(s.first_game) + " " + std::to_string(s.last_game) + "\n";
  }
  for (int i = 0; i < kGameStatusCount; ++i) {
    put(text, std::string("games ") + to_string(static_cast<GameStatus>(i)), state.counts.games[i]);
  }
  for (int i = 0; i < kTerminationCount; ++i) {
    put(text, std::string("termination ") + to_string(static_cast<Termination>(i)),
        state.counts.terminations[i]);
  }
  put(text, "positions", state.counts.positions);
  put(text, "fallbacks", state.counts.fallbacks);
  put(text, "fallback_max_nodes", state.counts.fallback_max_nodes);
  for (int i = 0; i < kVerdictCount; ++i) {
    put(text, std::string("verdict ") + to_string(static_cast<Verdict>(i)),
        state.counts.verdicts[i]);
  }
  put(text, "records", state.counts.records);
  text += "end\n";
  return text;
}

std::optional<JournalState> parse_journal(std::string_view text) {
  // Fields are read leniently, then the result must print back to exactly the same text. That
  // rejects a missing, repeated, reordered or extra line, a truncated file (no "end"), and any
  // number not in canonical form, without a second description of the format.
  JournalState state;
  std::string_view rest = text;
  while (!rest.empty()) {
    const std::size_t newline = rest.find('\n');
    if (newline == std::string_view::npos) return std::nullopt;
    const std::vector<std::string_view> words = split(rest.substr(0, newline));
    rest.remove_prefix(newline + 1);
    if (words.empty()) return std::nullopt;
    const std::string_view key = words[0];
    std::uint64_t value = 0;
    auto number = [&](std::size_t at) { return at < words.size() && parse_u64(words[at], value); };
    auto optional_number = [&](std::optional<std::uint64_t>& out) {
      if (words.size() == 2 && words[1] == "-") return true;
      if (!number(1)) return false;
      out = value;
      return true;
    };
    bool ok = true;
    if (key == "datagen" || key == "end") {
      // Checked by the round trip.
    } else if (key == "shard") {
      ok = number(1) && value <= 9999;
      state.shard = static_cast<int>(value);
    } else if (key == "shard_bytes") {
      ok = number(1);
      state.shard_bytes = value;
    } else if (key == "next_game") {
      ok = number(1);
      state.next_game = value;
    } else if (key == "first_game") {
      ok = optional_number(state.first_game);
    } else if (key == "last_game") {
      ok = optional_number(state.last_game);
    } else if (key == "finished") {
      ShardSummary s;
      ok = number(1) && value <= 9999;
      s.shard = static_cast<int>(value);
      ok = ok && number(2);
      s.bytes = value;
      ok = ok && number(3);
      s.first_game = value;
      ok = ok && number(4);
      s.last_game = value;
      state.finished.push_back(s);
    } else if (key == "positions") {
      ok = number(1);
      state.counts.positions = value;
    } else if (key == "fallbacks") {
      ok = number(1);
      state.counts.fallbacks = value;
    } else if (key == "fallback_max_nodes") {
      ok = number(1);
      state.counts.fallback_max_nodes = value;
    } else if (key == "records") {
      ok = number(1);
      state.counts.records = value;
    } else if (key == "games" || key == "termination" || key == "verdict") {
      ok = number(2);
      bool found = false;
      if (ok && key == "games") {
        for (int i = 0; i < kGameStatusCount && !found; ++i) {
          found = words[1] == to_string(static_cast<GameStatus>(i));
          if (found) state.counts.games[i] = value;
        }
      } else if (ok && key == "termination") {
        for (int i = 0; i < kTerminationCount && !found; ++i) {
          found = words[1] == to_string(static_cast<Termination>(i));
          if (found) state.counts.terminations[i] = value;
        }
      } else if (ok) {
        for (int i = 0; i < kVerdictCount && !found; ++i) {
          found = words[1] == to_string(static_cast<Verdict>(i));
          if (found) state.counts.verdicts[i] = value;
        }
      }
      ok = ok && found;
    } else {
      ok = false;
    }
    if (!ok) return std::nullopt;
  }
  if (journal_text(state) != text) return std::nullopt;
  return state;
}

fs::path shard_path(const fs::path& dir, int shard) {
  char name[32];
  std::snprintf(name, sizeof(name), "shard-%04d.bin", shard);
  return dir / name;
}

fs::path journal_path(const fs::path& dir) {
  return dir / "journal";
}

void replace_file(const fs::path& path, std::string_view text) {
  fs::path temporary = path;
  temporary += ".tmp";
  const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) fail("cannot create", temporary);
  try {
    write_all(fd, reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), temporary);
    full_sync(fd, temporary);
  } catch (...) {
    ::close(fd);
    throw;
  }
  if (::close(fd) != 0) fail("cannot close", temporary);
  // rename() replaces the target atomically: a reader sees the old file or the new one, never a
  // mix.
  if (::rename(temporary.c_str(), path.c_str()) != 0) fail("cannot rename to", path);
  sync_directory(path.has_parent_path() ? path.parent_path() : fs::path("."));
}

ShardWriter::ShardWriter(fs::path dir, JournalState state, std::uint64_t shard_records,
                         FaultHook fault)
    : dir_(std::move(dir)),
      state_(std::move(state)),
      shard_records_(shard_records),
      fault_(std::move(fault)) {
  // All checks come before the first change to any file, so a refused resume leaves the run as it
  // was.
  for (const ShardSummary& s : state_.finished) {
    if (size_of(shard_path(dir_, s.shard)) != s.bytes) {
      throw std::runtime_error(shard_path(dir_, s.shard).string() +
                               " does not have the length the journal records (" +
                               std::to_string(s.bytes) + " bytes)");
    }
  }
  const fs::path current = shard_path(dir_, state_.shard);
  const bool exists = fs::exists(current);
  if (state_.shard_bytes > 0 && (!exists || size_of(current) < state_.shard_bytes)) {
    throw std::runtime_error(current.string() + " is shorter than the journal records (" +
                             std::to_string(state_.shard_bytes) + " bytes)");
  }
  open_current(!exists);
  // Bytes past the journal are output of games after the last checkpoint; they are written again.
  if (::ftruncate(fd_, static_cast<off_t>(state_.shard_bytes)) != 0)
    fail("cannot truncate", current);
  if (::lseek(fd_, 0, SEEK_END) < 0) fail("cannot seek in", current);
  // A later shard exists only if a rollover was interrupted before the journal named it.
  for (const fs::directory_entry& entry : fs::directory_iterator(dir_)) {
    const std::string name = entry.path().filename().string();
    int number = 0;
    char tail = 0;
    if (std::sscanf(name.c_str(), "shard-%d.bi%c", &number, &tail) == 2 && tail == 'n' &&
        shard_path(dir_, number) == entry.path() && number > state_.shard) {
      fs::remove(entry.path());
    }
  }
}

ShardWriter::~ShardWriter() {
  close_current();
}

void ShardWriter::add(const GameOutput& game) {
  if (game.index < state_.next_game) {
    throw std::logic_error("game " + std::to_string(game.index) + " written out of order");
  }
  for (const Record& record : game.records)
    buffer_.insert(buffer_.end(), record.begin(), record.end());
  state_.shard_bytes += game.records.size() * kRecordBytes;
  if (!game.records.empty()) {
    if (!state_.first_game) state_.first_game = game.index;
    state_.last_game = game.index;
  }
  state_.counts.add(game.counts);
  state_.next_game = game.index + 1;
  if (buffer_.size() >= kBufferBytes) write_buffer();
}

bool ShardWriter::shard_full() const {
  return state_.shard_bytes >= shard_records_ * kRecordBytes;
}

void ShardWriter::roll() {
  if (!state_.first_game) throw std::logic_error("rollover of an empty shard");
  checkpoint();
  close_current();
  state_.finished.push_back(
      ShardSummary{state_.shard, state_.shard_bytes, *state_.first_game, *state_.last_game});
  ++state_.shard;
  state_.shard_bytes = 0;
  state_.first_game.reset();
  state_.last_game.reset();
  open_current(true);
  checkpoint();
}

void ShardWriter::checkpoint() {
  // Data first, journal second (data before journal is what makes a crash at any point safe:
  // the journal then names only bytes that are on disk).
  write_buffer();
  sync_data();
  write_journal();
}

void ShardWriter::open_current(bool create) {
  const fs::path path = shard_path(dir_, state_.shard);
  fd_ = ::open(path.c_str(), O_RDWR | (create ? O_CREAT | O_TRUNC : 0), 0644);
  if (fd_ < 0) fail("cannot open", path);
  // A new file's directory entry must be durable before the journal names the file.
  if (create) sync_directory(dir_);
}

void ShardWriter::write_buffer() {
  write_all(fd_, buffer_.data(), buffer_.size(), shard_path(dir_, state_.shard));
  buffer_.clear();
  if (fault_) fault_("data-written");
}

void ShardWriter::sync_data() {
  full_sync(fd_, shard_path(dir_, state_.shard));
  if (fault_) fault_("data-synced");
}

void ShardWriter::write_journal() {
  replace_file(journal_path(dir_), journal_text(state_));
  if (fault_) fault_("journal-replaced");
}

void ShardWriter::close_current() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

}  // namespace engine::datagen
