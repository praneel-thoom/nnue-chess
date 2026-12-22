// Position: the only way engine code changes a board.
//
// Wraps the vendored chess-library board (docs/decisions.md D-001, D-013). Two guarantees that
// the library alone does not give:
//   1. A Position always holds a consistent position. from_fen rejects bad input.
//   2. key() depends only on the position, not on the moves that led to it.
#pragma once

#include <chess.hpp>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

using Color = chess::Color;
using Move = chess::Move;
using MoveList = chess::Movelist;
using Piece = chess::Piece;
using PieceType = chess::PieceType;
using Square = chess::Square;

// What a move does to the pieces, read from the position before the move is made. Unused squares
// are NO_SQ and unused pieces are NONE. The board after the move is the board before it with
// `from`, `captured_sq` and `rook_from` cleared, then `promotion` (or `moved` if there is none)
// placed on `to` and the rook placed on `rook_to`.
struct MoveFacts {
  // Still the pawn when promoting.
  Piece moved;
  Square from;
  // Where the piece lands: g1 or c1 for white castling, not the rook square the library encodes.
  Square to;
  Piece captured;
  // Differs from `to` for en passant.
  Square captured_sq;
  Piece promotion;
  // Set only for castling.
  Square rook_from;
  Square rook_to;
};

// Do not create Position objects with static storage duration. The library fills its attack tables
// during dynamic initialisation, whose order across source files is unspecified.
class Position {
 public:
  static Position startpos();

  // Returns nullopt unless the FEN has 4 or 6 fields and describes a consistent position. Two
  // things are normalised rather than rejected: an en passant square on which no legal capture
  // exists is dropped, and fullmove number 0 becomes 1. The halfmove clock is limited to 150 and
  // the fullmove number to 9999, so fen() of a position played on past a limit is not accepted.
  static std::optional<Position> from_fen(std::string_view fen);

  // The move must be legal in this position. Each make is undone by the matching unmake, in
  // reverse order, and null moves must be paired with unmake_null.
  void make(Move move);
  void unmake();

  // Passes the turn. Not allowed while in check, since the king could then be captured.
  void make_null();
  void unmake_null();

  // Call before make(move). The move must be legal and not a null move.
  MoveFacts move_facts(Move move) const;

  std::uint64_t key() const;
  std::string fen() const;
  Color side_to_move() const;
  Piece piece_at(Square sq) const;
  bool in_check() const;
  // Replaces the contents of `out` with all legal moves.
  void legal_moves(MoveList& out) const;
  // Replaces the contents of `out` with the legal moves that can change the material balance at
  // once: captures, en passant included, and promotions to a queen with or without capture.
  // Underpromotions are left out. An empty list does not mean that there is no legal move.
  void legal_tactical_moves(MoveList& out) const;

  // Draw tests for a search node `ply` plies below the root of the search.
  //
  // True if this position occurred at least twice before (threefold repetition), or once before
  // at a point strictly after the root, that is fewer than `ply` plies ago. With `ply` 0 only a
  // threefold repetition counts. See docs/decisions.md D-015.
  bool is_repetition(int ply) const;
  // True if this position occurred at any earlier point, before or inside the search. A search
  // result for it then depends on the history, because one more occurrence would be a draw.
  bool occurred_before() const;
  // Bare kings, one minor piece, or two bishops on squares of the same colour. No side can mate.
  bool is_insufficient_material() const;
  // Plies since the last capture or pawn move. The game is drawn at 100 unless that ply mated.
  int halfmove_clock() const;

  // UCI text, with castling written as the king's own move (e1g1).
  static std::string to_uci(Move move);
  // Returns nullopt unless the text names a legal move in this position.
  std::optional<Move> parse_uci(std::string_view text) const;

  // Read access for bitboard queries. Moves must go through make and unmake.
  const chess::Board& raw() const { return board_; }

 private:
  explicit Position(const chess::Board& board) : board_(board) {}

  struct Played {
    Move move;
    std::uint64_t key;  // of the position before the move
  };

  chess::Board board_;
  std::vector<Played> played_;  // moves made so far, null moves included
};

}  // namespace engine
