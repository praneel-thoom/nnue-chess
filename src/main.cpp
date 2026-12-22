// Entry point: the engine speaks UCI on standard input and output (docs/decisions.md D-021).
#include <iostream>

#include "uci/uci.hpp"

int main() {
  return engine::uci::run_uci(std::cin, std::cout, std::cerr);
}
