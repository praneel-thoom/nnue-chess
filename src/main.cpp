// Minimal UCI stub. Replaced when the full UCI loop lands (M2).
#include <iostream>
#include <string>

int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line == "uci") {
      std::cout << "id name nnue-chess\n"
                << "id author Praneel Thoom\n"
                << "uciok\n";
    } else if (line == "isready") {
      std::cout << "readyok\n";
    } else if (line == "quit") {
      break;
    }
    std::cout.flush();
  }
  return 0;
}
