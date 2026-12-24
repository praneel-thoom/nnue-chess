#include "datagen/check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <unordered_set>

#include "board/position.hpp"
#include "datagen/format.hpp"
#include "datagen/game.hpp"
#include "datagen/run.hpp"
#include "datagen/writer.hpp"
#include "search/score.hpp"

namespace engine::datagen {
namespace {

namespace fs = std::filesystem;

std::optional<std::string> read_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

// Games end at halfmove clock 100 before a move is searched (D-030), so no stored position has
// more.
constexpr int kMaxStoredHalfmove = 99;
// Score histogram: buckets of 100 cp from -1000 to 1000, plus one bucket on each side for the rest.
constexpr int kScoreBucket = 100;
constexpr int kScoreLimit = 1000;

struct Statistics {
  std::uint64_t shards = 0;
  std::uint64_t records = 0;
  std::uint64_t games = 0;
  std::array<std::uint64_t, 3> results{};  // games by result byte
  std::uint64_t min_records_per_game = 0;
  std::uint64_t max_records_per_game = 0;
  std::uint64_t duplicates = 0;
  std::map<int, std::uint64_t> scores;  // by bucket lower bound
  std::array<std::uint64_t, 33> pieces{};

  void end_game(std::uint64_t records_in_game) {
    if (records_in_game == 0) return;
    min_records_per_game =
        games == 1 ? records_in_game : std::min(min_records_per_game, records_in_game);
    max_records_per_game = std::max(max_records_per_game, records_in_game);
  }
};

int score_bucket(int score) {
  if (score < -kScoreLimit) return -kScoreLimit - kScoreBucket;
  if (score >= kScoreLimit) return kScoreLimit;
  // Floor division, so that -1 goes to [-100, 0).
  return (score >= 0 ? score / kScoreBucket : -((-score + kScoreBucket - 1) / kScoreBucket)) *
         kScoreBucket;
}

std::string statistics_text(const Statistics& s, const JournalState& journal) {
  std::ostringstream out;
  out << "shards " << s.shards << "\n"
      << "records " << s.records << "\n"
      << "games_with_records " << s.games << "\n"
      << "games_black_wins " << s.results[0] << "\n"
      << "games_draws " << s.results[1] << "\n"
      << "games_white_wins " << s.results[2] << "\n"
      << "records_per_game_min " << s.min_records_per_game << "\n"
      << "records_per_game_max " << s.max_records_per_game << "\n"
      << "duplicate_keys_within_shards " << s.duplicates << "\n";
  for (const auto& [bucket, count] : s.scores) {
    if (bucket < -kScoreLimit) {
      out << "score_from_white_below_" << -kScoreLimit << " " << count << "\n";
    } else if (bucket >= kScoreLimit) {
      out << "score_from_white_from_" << kScoreLimit << " " << count << "\n";
    } else {
      out << "score_from_white_" << bucket << "_to_" << bucket + kScoreBucket - 1 << " " << count
          << "\n";
    }
  }
  for (std::size_t n = 0; n < s.pieces.size(); ++n) {
    if (s.pieces[n] > 0) out << "pieces_" << n << " " << s.pieces[n] << "\n";
  }
  // The run's own counts from the journal, which cover games and positions that wrote no record.
  const Counts& c = journal.counts;
  for (int i = 0; i < kGameStatusCount; ++i) {
    out << "journal_games_" << to_string(static_cast<GameStatus>(i)) << " " << c.games[i] << "\n";
  }
  for (int i = 0; i < kTerminationCount; ++i) {
    out << "journal_termination_" << to_string(static_cast<Termination>(i)) << " "
        << c.terminations[i] << "\n";
  }
  out << "journal_positions " << c.positions << "\n";
  out << "journal_fallbacks " << c.fallbacks << "\n";
  out << "journal_fallback_max_nodes " << c.fallback_max_nodes << "\n";
  for (int i = 0; i < kVerdictCount; ++i) {
    out << "journal_verdict_" << to_string(static_cast<Verdict>(i)) << " " << c.verdicts[i] << "\n";
  }
  out << "journal_next_game " << journal.next_game << "\n";
  return out.str();
}

// The shards the journal names, in order: (number, recorded length, first game, last game).
struct ShardPlan {
  int shard;
  std::uint64_t bytes;
  std::optional<std::uint64_t> first_game;
  std::optional<std::uint64_t> last_game;
};

}  // namespace

CheckResult check_run(const fs::path& dir, std::uint64_t fen_stride, std::ostream* fens) {
  CheckResult result;
  auto fail = [&result](const std::string& text) { result.failures.push_back(text); };

  const std::optional<std::string> run_text = read_file(dir / "run.json");
  if (!run_text) {
    fail("run.json missing or unreadable in " + dir.string());
    return result;
  }
  if (!parse_run_json(*run_text)) fail("run.json is not a run file of this format");
  const std::optional<std::string> journal_raw = read_file(journal_path(dir));
  const std::optional<JournalState> journal =
      journal_raw ? parse_journal(*journal_raw) : std::nullopt;
  if (!journal) {
    fail(journal_raw && is_journal_version_one(*journal_raw)
             ? "journal of format version 1 in " + dir.string() +
                   ", written before the fallback counts (D-032); generate the run again"
             : "journal missing or unreadable in " + dir.string());
    return result;
  }

  // Structure.
  std::vector<ShardPlan> plan;
  for (std::size_t i = 0; i < journal->finished.size(); ++i) {
    const ShardSummary& s = journal->finished[i];
    if (s.shard != static_cast<int>(i)) fail("journal: finished shards are not numbered from 0");
    plan.push_back({s.shard, s.bytes, s.first_game, s.last_game});
  }
  if (journal->shard != static_cast<int>(plan.size())) {
    fail("journal: the current shard does not follow the finished ones");
  }
  plan.push_back({journal->shard, journal->shard_bytes, journal->first_game, journal->last_game});
  for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    // Any shard-*.bin file other than the journal's shards, by name: no number is parsed, so an
    // odd name (shard-1.bin, a number past int) is reported as well.
    const bool shard_like = name.size() > 10 && name.rfind("shard-", 0) == 0 &&
                            name.compare(name.size() - 4, 4, ".bin") == 0;
    bool named = false;
    for (const ShardPlan& shard : plan) {
      named = named || shard_path(dir, shard.shard).filename() == entry.path().filename();
    }
    if (shard_like && !named) fail(name + " is not named by the journal");
  }

  Statistics stats;
  std::uint64_t index = 0;  // over the whole run
  std::optional<std::uint64_t> previous_shard_last;
  for (const ShardPlan& shard : plan) {
    const fs::path path = shard_path(dir, shard.shard);
    const std::string name = path.filename().string();
    const std::optional<std::string> bytes = read_file(path);
    if (!bytes) {
      fail(name + " missing");
      continue;
    }
    ++stats.shards;
    if (bytes->size() != shard.bytes) {
      fail(name + " length " + std::to_string(bytes->size()) + ", the journal records " +
           std::to_string(shard.bytes));
    }
    if (bytes->size() % kRecordBytes != 0) fail(name + " length is not a multiple of 32");
    const std::size_t count = bytes->size() / kRecordBytes;
    if (count > 0 && !shard.first_game) fail(name + " holds records but the journal names no game");

    std::unordered_set<std::uint64_t> keys;
    std::uint64_t game = shard.first_game.value_or(0);
    std::optional<std::uint16_t> previous_id;
    Result game_result = Result::kDraw;
    unsigned game_fullmove = 0;
    std::uint64_t records_in_game = 0;
    for (std::size_t k = 0; k < count; ++k, ++index) {
      Record record{};
      for (std::size_t b = 0; b < kRecordBytes; ++b) {
        record[b] = static_cast<std::uint8_t>((*bytes)[k * kRecordBytes + b]);
      }
      const std::string where =
          "record " + std::to_string(index) + " (" + name + " #" + std::to_string(k) + "): ";
      ++stats.records;
      const std::optional<DecodedRecord> decoded = decode(record);
      if (!decoded) {
        fail(where + "does not decode");
        continue;
      }
      if (fens != nullptr && index % fen_stride == 0) {
        *fens << "fen " << index << " " << decoded->fen << "\n";
      }
      const Labels& labels = decoded->labels;

      // Game boundaries and indices: ids increase modulo 2^16 within a shard (games are written in
      // index order), so the difference of two ids, taken in 16 bits, is the step in game index.
      const bool new_game = !previous_id || labels.game_id != *previous_id;
      if (!previous_id) {
        if (shard.first_game && labels.game_id != static_cast<std::uint16_t>(*shard.first_game)) {
          fail(where + "game id " + std::to_string(labels.game_id) +
               " is not the low 16 bits of the journal's first game " +
               std::to_string(*shard.first_game));
        }
      } else if (new_game) {
        game += static_cast<std::uint16_t>(labels.game_id - *previous_id);
      }
      if (new_game) {
        stats.end_game(records_in_game);
        records_in_game = 0;
        ++stats.games;
        ++stats.results[static_cast<int>(labels.result)];
        if (game >= journal->next_game) {
          fail(where + "game " + std::to_string(game) + " is not below the journal's next game " +
               std::to_string(journal->next_game));
        }
      }
      ++records_in_game;
      previous_id = labels.game_id;

      const std::optional<Position> pos = Position::from_fen(decoded->fen);
      if (!pos) {
        fail(where + "Position refuses the FEN " + decoded->fen);
        continue;
      }
      // decode() checks the layout only; a record the engine would not write (an en passant file
      // with no capture, a castling right without its rook) parses to another position.
      const std::optional<Record> again = encode(*pos, labels);
      if (!again || *again != record) fail(where + "does not re-encode to the same bytes");
      if (pos->in_check()) fail(where + "side to move in check: " + decoded->fen);
      if (is_mate_score(labels.score_white)) {
        fail(where + "mate score " + std::to_string(labels.score_white));
      }
      if (pos->halfmove_clock() > kMaxStoredHalfmove) {
        fail(where + "halfmove clock " + std::to_string(pos->halfmove_clock()) + " above 99");
      }
      const unsigned fullmove = static_cast<unsigned>(pos->raw().fullMoveNumber());
      if (!new_game) {
        if (labels.result != game_result)
          fail(where + "result differs within game " + std::to_string(game));
        if (fullmove < game_fullmove) {
          fail(where + "fullmove " + std::to_string(fullmove) + " decreases within game " +
               std::to_string(game));
        }
      }
      game_result = labels.result;
      game_fullmove = fullmove;

      if (!keys.insert(pos->key()).second) ++stats.duplicates;
      ++stats.scores[score_bucket(labels.score_white)];
      ++stats.pieces[static_cast<std::size_t>(std::popcount(pos->raw().occ().getBits()))];
    }
    stats.end_game(records_in_game);
    if (count > 0 && shard.first_game) {
      if (shard.last_game && game != *shard.last_game) {
        fail(name + ": rebuilt last game " + std::to_string(game) + ", the journal records " +
             std::to_string(*shard.last_game) +
             " (a gap of 65,536 games or more, or wrong game ids)");
      }
      if (previous_shard_last && *shard.first_game <= *previous_shard_last) {
        fail(name + ": first game " + std::to_string(*shard.first_game) +
             " does not follow the previous shard's last game");
      }
      previous_shard_last = shard.last_game;
    }
  }
  if (stats.records != journal->counts.records) {
    fail("records: the shards hold " + std::to_string(stats.records) + ", the journal records " +
         std::to_string(journal->counts.records));
  }
  result.statistics = statistics_text(stats, *journal);
  return result;
}

int datacheck_command(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
  std::uint64_t stride = 0;
  const bool with_fens = args.size() == 3 && args[1] == "--fens";
  if (with_fens) {
    const std::string& text = args[2];
    const auto [end, status] = std::from_chars(text.data(), text.data() + text.size(), stride);
    if (status != std::errc() || end != text.data() + text.size() || stride == 0) {
      err << "datacheck: --fens needs a stride of at least 1\n";
      return 2;
    }
  }
  if (args.size() != 1 && !with_fens) {
    err << "usage: engine datacheck <run dir> [--fens <stride>]\n";
    return 2;
  }
  const CheckResult result = check_run(args[0], with_fens ? stride : 1, with_fens ? &out : nullptr);
  out << result.statistics;
  for (const std::string& failure : result.failures) out << "FAIL " << failure << "\n";
  if (result.failures.empty()) {
    out << "datacheck: pass\n";
    return 0;
  }
  out << "datacheck: fail " << result.failures.size() << "\n";
  return 1;
}

}  // namespace engine::datagen
