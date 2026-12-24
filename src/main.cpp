// Entry point: `engine bench [depth]` runs the bench and exits, `engine datagen ...` runs or
// resumes a data generation run (src/datagen/run.hpp, D-030); otherwise the engine speaks UCI on
// standard input and output (docs/decisions.md D-021).
#include <atomic>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "bench/bench.hpp"
#include "datagen/run.hpp"
#include "search/score.hpp"
#include "uci/uci.hpp"

namespace {

// Exit status 0 when the run is complete or stopped (resumable), 1 when it was refused, 2 on an
// error.
int run_datagen_command(int argc, char** argv) {
  namespace datagen = engine::datagen;
  const std::vector<std::string> args(argv + 2, argv + argc);
  auto parsed = datagen::parse_datagen_args(args);
  if (const std::string* error = std::get_if<std::string>(&parsed)) {
    std::cerr << "datagen: " << *error << "\n" << datagen::datagen_usage();
    return 1;
  }
  // Static: the signal handlers keep a pointer to it until the process ends.
  static std::atomic<bool> stop{false};
  datagen::install_stop_signals(stop);
  const datagen::RunOutcome outcome =
      datagen::run_datagen(std::get<datagen::RunOptions>(parsed), stop, std::cerr);
  std::cerr << "datagen: " << outcome.message << "\n";
  switch (outcome.status) {
    case datagen::RunStatus::kComplete:
    case datagen::RunStatus::kStopped:
      return 0;
    case datagen::RunStatus::kRefused:
      return 1;
    case datagen::RunStatus::kError:
      break;
  }
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string_view(argv[1]) == "bench") {
    const std::optional<int> depth =
        engine::parse_bench_depth(argc >= 3 ? std::string_view(argv[2]) : std::string_view());
    if (argc > 3 || !depth) {
      std::cerr << "usage: engine bench [depth], depth 1 to " << engine::kMaxDepth << "\n";
      return 1;
    }
    engine::run_bench(*depth, std::cout, std::cerr);
    return 0;
  }
  if (argc >= 2 && std::string_view(argv[1]) == "datagen") return run_datagen_command(argc, argv);
  if (argc >= 2) {
    std::cerr << "usage: engine [bench [depth] | datagen <options>]\n";
    return 1;
  }
  return engine::uci::run_uci(std::cin, std::cout, std::cerr);
}
