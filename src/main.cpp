// Entry point: `engine bench [depth]` runs the bench and exits; otherwise the engine speaks UCI on
// standard input and output (docs/decisions.md D-021).
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

#include "bench/bench.hpp"
#include "search/score.hpp"
#include "uci/uci.hpp"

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
  if (argc >= 2) {
    std::cerr << "usage: engine [bench [depth]]\n";
    return 1;
  }
  return engine::uci::run_uci(std::cin, std::cout, std::cerr);
}
