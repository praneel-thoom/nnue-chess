// The colour flip of INV-S5: the same position with the colours exchanged.
#pragma once

#include <cctype>
#include <sstream>
#include <string>

namespace engine::testing {

// Ranks reversed, colours and the side to move exchanged, castling rights exchanged, en passant
// square mirrored. The clocks stay. Expects a FEN with all six fields, as Position::fen() writes.
inline std::string flip_fen(const std::string& fen) {
  std::istringstream in(fen);
  std::string board, side, castling, ep, halfmove, fullmove;
  in >> board >> side >> castling >> ep >> halfmove >> fullmove;
  std::string flipped_board;
  std::istringstream ranks(board);
  std::string rank;
  while (std::getline(ranks, rank, '/')) {
    for (char& c : rank) {
      c = std::isupper(static_cast<unsigned char>(c)) != 0
              ? static_cast<char>(std::tolower(static_cast<unsigned char>(c)))
              : static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    flipped_board = flipped_board.empty() ? rank : rank + "/" + flipped_board;
  }
  std::string flipped_castling = "-";
  if (castling != "-") {
    std::string upper, lower;
    for (const char c : castling) {
      if (std::isupper(static_cast<unsigned char>(c)) != 0) {
        lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      } else {
        upper += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
      }
    }
    flipped_castling = upper + lower;
  }
  if (ep != "-") ep[1] = static_cast<char>('1' + ('8' - ep[1]));
  return flipped_board + " " + (side == "w" ? "b" : "w") + " " + flipped_castling + " " + ep + " " +
         halfmove + " " + fullmove;
}

}  // namespace engine::testing
