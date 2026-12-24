// Validation of a data generation run directory (`engine datacheck`): the structural and per-record
// checks that need the engine's own decoder and Position (INV-D1, INV-D3), plus statistics.
// train/enginetools/datacheck.py adds the checks that run outside the engine: SHA-256 manifest,
// cross-language decode, replay of games and the engine search of sampled records.
#pragma once

#include <cstdint>
#include <filesystem>
#include <ostream>
#include <string>
#include <vector>

namespace engine::datagen {

struct CheckResult {
  // One line per failed check; empty when the run passes.
  std::vector<std::string> failures;
  // Statistics, reported and not checked: one "name value" line each.
  std::string statistics;
};

// Checks the run in `dir` against its run.json and journal:
//
// - Structure: every shard the journal names exists with the recorded length (a multiple of 32), no
//   other shard file exists, and the record total equals the journal's.
// - Each record decodes; Position::from_fen accepts the decoded FEN; encoding that position with
//   the decoded labels gives back the same bytes (decode checks structure only, so this rejects
//   records the engine would not write, such as an en passant file with no legal capture); side to
//   move not in check; score not a mate score; halfmove clock at most 99 (games end at 100).
// - Within a game (consecutive records with one game id): one result, fullmove never decreasing.
// - Game indices: rebuilt from the journal's first game of each shard and the 16-bit ids, which
//   increase modulo 2^16 (gaps allowed: a game may write no records). The rebuilt last game of each
//   shard must equal the journal's, which fails if a gap reached 2^16 games, and every index must
//   be below the journal's next game.
//
// If `fens` is not null, writes "fen <index> <FEN>" for each record whose index over the whole run
// (shards in order) is a multiple of `fen_stride`, for the cross-language check.
CheckResult check_run(const std::filesystem::path& dir, std::uint64_t fen_stride,
                      std::ostream* fens);

// `engine datacheck <run dir> [--fens <stride>]`. Writes the FEN lines (streamed as the records
// are read, so their memory does not grow with the run), then the statistics, then each failure as
// "FAIL <text>", and a last line "datacheck: pass" or "datacheck: fail <n>". Exit status 0 on pass,
// 1 on a failed check, 2 on bad arguments.
int datacheck_command(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

}  // namespace engine::datagen
