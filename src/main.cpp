// Minimal UCI stub. Replaced when the full UCI loop lands (M2).
#include <iostream>
#include <sstream>
#include <string>

#include "board/position.hpp"
#include "uci/perft_command.hpp"

int main() {
  // Local, not global: the library's attack tables may not be ready during static initialisation
  // (see position.hpp).
  engine::Position pos = engine::Position::startpos();

  std::string line;
  while (std::getline(std::cin, line)) {
    // Reading the first word, rather than comparing the whole line, tolerates extra spaces and a
    // trailing carriage return. An empty line leaves `command` empty and is ignored.
    std::istringstream words(line);
    std::string command;
    words >> command;

    if (command == "uci") {
      std::cout << "id name nnue-chess\n"
                << "id author Praneel Thoom\n"
                << "uciok\n";
    } else if (command == "isready") {
      std::cout << "readyok\n";
    } else if (command == "perft") {
      // The stream now stands after the first word, so the command sees only its arguments.
      engine::perft_command(pos, words, std::cout);
    } else if (command == "quit") {
      break;
    }
    // A GUI reads through a pipe, which is not flushed at line ends.
    std::cout.flush();
  }
  return 0;
}
