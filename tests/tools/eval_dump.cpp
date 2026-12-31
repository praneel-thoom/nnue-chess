// Prints evaluate_hce for each 32-byte record of a file, one integer per line, from the side to
// move and in file order. The tuner's Python evaluation is compared with it on real positions
// (train/tuner/tune.py --check-parity). A separate program, so that the engine needs no command
// that only a check uses.
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>

#include "board/position.hpp"
#include "datagen/format.hpp"
#include "eval/hce/hce.hpp"

int main(int argc, char** argv) {
  using namespace engine;
  if (argc != 2) {
    std::fprintf(stderr, "usage: eval_dump <records.bin>\n");
    return 2;
  }
  // A directory opens like a file and then reads as empty, which would look like a file without
  // records.
  if (std::filesystem::is_directory(argv[1])) {
    std::fprintf(stderr, "eval_dump: %s is a directory\n", argv[1]);
    return 1;
  }
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "eval_dump: cannot open %s\n", argv[1]);
    return 1;
  }
  datagen::Record record;
  std::size_t index = 0;
  // Reading through char* is the access the language allows for any object's bytes.
  while (in.read(reinterpret_cast<char*>(record.data()), datagen::kRecordBytes)) {
    const std::optional<datagen::DecodedRecord> decoded = datagen::decode(record);
    const std::optional<Position> pos =
        decoded ? Position::from_fen(decoded->fen) : std::optional<Position>();
    // Stopping keeps line i equal to record i. A skipped record would shift all later scores.
    if (!pos) {
      std::fprintf(stderr, "eval_dump: record %zu is not a legal position\n", index);
      return 1;
    }
    std::printf("%d\n", evaluate_hce(*pos));
    ++index;
  }
  // A failed read of zero bytes is the end of the file. Anything else is a cut record or an error.
  if (!in.eof() || in.gcount() != 0) {
    std::fprintf(stderr, "eval_dump: incomplete record %zu\n", index);
    return 1;
  }
  return std::fflush(stdout) == 0 ? 0 : 1;
}
