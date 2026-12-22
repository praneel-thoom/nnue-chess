#include "board/position.hpp"

#include <array>
#include <cassert>
#include <charconv>
#include <cstddef>

namespace engine {
namespace {

// Splits on single spaces. Returns the number of fields, or 0 if there are more than six or one
// is empty (leading, trailing or repeated spaces).
std::size_t split_fields(std::string_view fen, std::array<std::string_view, 6>& fields) {
  std::size_t count = 0;
  while (count < fields.size()) {
    const std::size_t space = fen.find(' ');
    const std::string_view field = fen.substr(0, space);
    if (field.empty()) return 0;
    fields[count++] = field;
    if (space == std::string_view::npos) return count;
    fen.remove_prefix(space + 1);
  }
  return 0;
}

// The library replaces text that is not a number by a default and clamps the rest, so the
// counters are checked here. from_chars on an unsigned type accepts no sign and no spaces.
bool is_counter(std::string_view text, unsigned max) {
  unsigned value = 0;
  const char* end = text.data() + text.size();
  const auto [ptr, error] = std::from_chars(text.data(), end, value);
  return error == std::errc() && ptr == end && value <= max;
}

bool has_valid_kings_and_pawns(const chess::Board& board) {
  // Everything later, in this file and in the library, looks up "the" king of a side.
  if (board.pieces(PieceType::KING, Color::WHITE).count() != 1) return false;
  if (board.pieces(PieceType::KING, Color::BLACK).count() != 1) return false;
  constexpr chess::Bitboard kEdgeRanks(0xFF000000000000FFull);
  return (board.pieces(PieceType::PAWN) & kEdgeRanks).empty();
}

// Every piece beyond the initial set must be a promoted pawn. With one king this also implies at
// most eight pawns and at most 16 pieces per side: 1 king + 7 initial pieces + promoted + pawns
// is at most 16 when promoted + pawns is at most 8. The move list holds 256 moves and INV-T3
// assumes 32 pieces, so both rely on this.
bool has_reachable_material(const chess::Board& board, Color side) {
  const auto extra = [&](PieceType type, int initial) {
    const int count = board.pieces(type, side).count();
    return count > initial ? count - initial : 0;
  };
  const int promoted = extra(PieceType::KNIGHT, 2) + extra(PieceType::BISHOP, 2) +
                       extra(PieceType::ROOK, 2) + extra(PieceType::QUEEN, 1);
  return promoted + board.pieces(PieceType::PAWN, side).count() <= 8;
}

// A move gives check with the moved piece, with a line that it opens, or with both. Only en
// passant can open two lines, since it removes two pawns; the pawn itself then gives no check, and
// the lines are never both diagonals because the two pawns stood on squares of opposite colour. So
// there are at most two checkers, at most one of them a knight or pawn, and at most one on a
// diagonal. The library's move generator relies on this: it counts two knights as one check, for
// example, and would then allow capturing one of them while the other still attacks the king.
bool has_possible_checks(const chess::Board& board) {
  const chess::Bitboard checkers = board.checkers();
  const chess::Bitboard leapers = board.pieces(PieceType::KNIGHT, PieceType::PAWN);
  const chess::Bitboard diagonals =
      chess::attacks::bishop(board.kingSq(board.sideToMove()), board.occ()) &
      board.pieces(PieceType::BISHOP, PieceType::QUEEN);
  return checkers.count() <= 2 && (checkers & leapers).count() <= 1 &&
         (checkers & diagonals).count() <= 1;
}

// The library skips characters it does not know, drops a right that has no rook, and otherwise
// picks another rook on that side, which gives Chess960 castling. All of these are errors here.
bool is_castling_valid(const chess::Board& board, std::string_view text) {
  if (text == "-") return true;
  constexpr std::string_view kLetters = "KQkq";
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (kLetters.find(text[i]) == std::string_view::npos) return false;
    if (text.find(text[i], i + 1) != std::string_view::npos) return false;  // repeated
    const bool white = text[i] == 'K' || text[i] == 'Q';
    const bool king_side = text[i] == 'K' || text[i] == 'k';
    const Color color = white ? Color::WHITE : Color::BLACK;
    const Square king_sq = Square(Square::SQ_E1).relative_square(color);
    const Square rook_sq = Square(king_side ? Square::SQ_H1 : Square::SQ_A1).relative_square(color);
    if (board.at(king_sq) != Piece(PieceType::KING, color)) return false;
    if (board.at(rook_sq) != Piece(PieceType::ROOK, color)) return false;
  }
  return true;
}

// True if our king was already attacked before the opponent's pawn moved from `origin` to
// `pawn_sq`. The opponent would then have moved while we stood in check, which is impossible.
bool was_attacked_before_push(const chess::Board& board, Square origin, Square pawn_sq) {
  const Color us = board.sideToMove();
  const Square king_sq = board.kingSq(us);
  const chess::Bitboard origin_bb = chess::Bitboard::fromSquare(origin);
  const chess::Bitboard pawn_bb = chess::Bitboard::fromSquare(pawn_sq);
  // `origin` is empty and `pawn_sq` holds the pawn, so flipping both bits takes the push back.
  const chess::Bitboard occ = board.occ() ^ origin_bb ^ pawn_bb;
  const chess::Bitboard pawns = board.pieces(PieceType::PAWN, ~us) ^ origin_bb ^ pawn_bb;
  const chess::Bitboard queens = board.pieces(PieceType::QUEEN, ~us);
  const chess::Bitboard attackers =
      // Pawn attacks are symmetric: enemy pawns attack us from where our pawn on king_sq attacks.
      (chess::attacks::pawn(us, king_sq) & pawns) |
      (chess::attacks::knight(king_sq) & board.pieces(PieceType::KNIGHT, ~us)) |
      (chess::attacks::bishop(king_sq, occ) & (board.pieces(PieceType::BISHOP, ~us) | queens)) |
      (chess::attacks::rook(king_sq, occ) & (board.pieces(PieceType::ROOK, ~us) | queens));
  return !attackers.empty();
}

// The square must be one that the opponent's pawn can have just crossed. The library checks only
// that some pawn could capture onto it, not that there is a pawn to capture. It also assumes that
// the double push was possible: otherwise it can generate a capture that exposes our king, or keep
// the square, and so change the key, when we are in double check. Its parser has already checked
// that the text is "-" or a square.
bool is_en_passant_valid(const chess::Board& board, std::string_view text) {
  if (text == "-") return true;
  const Color us = board.sideToMove();
  const Square sq(text);
  const chess::Rank rank = us == Color::WHITE ? chess::Rank::RANK_6 : chess::Rank::RANK_3;
  if (sq.rank() != rank) return false;
  // The pushed pawn came from the rank behind `sq`, seen from the opponent, and stands in front.
  const int forward = us == Color::WHITE ? -8 : 8;
  const Square pawn_sq(sq.index() + forward);
  const Square origin(sq.index() - forward);
  return board.at(sq) == Piece::NONE && board.at(pawn_sq) == Piece(PieceType::PAWN, ~us) &&
         board.at(origin) == Piece::NONE && !was_attacked_before_push(board, origin, pawn_sq);
}

}  // namespace

Position Position::startpos() {
  return Position(chess::Board());
}

std::optional<Position> Position::from_fen(std::string_view fen) {
  std::array<std::string_view, 6> fields;
  const std::size_t count = split_fields(fen, fields);
  if (count != 4 && count != 6) return std::nullopt;

  if (count == 6) {
    // The library stores the clock in 8 bits, so it would wrap at 256. The limit leaves search
    // more than 100 plies of room, and a game ends at 150 at the latest (the 75-move rule).
    constexpr unsigned kMaxHalfmoveClock = 150;
    // Far above any real game, and far below the library's 16-bit ply counter.
    constexpr unsigned kMaxFullmoveNumber = 9999;
    if (!is_counter(fields[4], kMaxHalfmoveClock)) return std::nullopt;
    if (!is_counter(fields[5], kMaxFullmoveNumber)) return std::nullopt;
  }

  // setFen rather than the Board constructor, which ignores a parse failure.
  chess::Board board;
  if (!board.setFen(fen)) return std::nullopt;

  if (!has_valid_kings_and_pawns(board)) return std::nullopt;
  if (!has_reachable_material(board, Color::WHITE)) return std::nullopt;
  if (!has_reachable_material(board, Color::BLACK)) return std::nullopt;

  // If the side that just moved is in check, its king could be captured.
  const Color us = board.sideToMove();
  if (board.isAttacked(board.kingSq(~us), us)) return std::nullopt;
  if (!has_possible_checks(board)) return std::nullopt;

  if (!is_castling_valid(board, fields[2])) return std::nullopt;
  if (!is_en_passant_valid(board, fields[3])) return std::nullopt;
  return Position(board);
}

void Position::make(Move move) {
  assert(move != Move(Move::NULL_MOVE) && move != Move(Move::NO_MOVE));
  played_.push_back({move, key()});
  // <true> records the en passant square only when a legal capture exists, as setFen does. The
  // default records it whenever a pawn attacks the square, so one position could have two keys
  // depending on how it was reached. That would split transposition table entries and hide
  // repetitions. No other code in src/ may play a move on the board directly.
  board_.makeMove<true>(move);
}

// The library needs the same move back and silently corrupts the board if it gets another one.
// Keeping our own stack makes that mistake impossible for callers.
void Position::unmake() {
  assert(!played_.empty() && played_.back().move != Move(Move::NULL_MOVE));
  board_.unmakeMove(played_.back().move);
  played_.pop_back();
}

void Position::make_null() {
  assert(!in_check());
  // Recorded so that a mismatched unmake is caught by the asserts.
  played_.push_back({Move(Move::NULL_MOVE), key()});
  board_.makeNullMove();
}

void Position::unmake_null() {
  assert(!played_.empty() && played_.back().move == Move(Move::NULL_MOVE));
  board_.unmakeNullMove();
  played_.pop_back();
}

MoveFacts Position::move_facts(Move move) const {
  assert(move != Move(Move::NULL_MOVE) && move != Move(Move::NO_MOVE));
  const Color us = side_to_move();
  const Square target = move.to();

  MoveFacts facts;  // pieces start as NONE and squares as NO_SQ
  facts.moved = piece_at(move.from());
  facts.from = move.from();
  facts.to = target;

  if (move.typeOf() == Move::CASTLING) {
    // The library encodes castling as king takes own rook, so `target` holds the rook. It must
    // not be reported as a capture, and the king lands elsewhere.
    const bool king_side = target > move.from();
    facts.to = Square::castling_king_square(king_side, us);
    facts.rook_from = target;
    facts.rook_to = Square::castling_rook_square(king_side, us);
    return facts;
  }

  if (move.typeOf() == Move::ENPASSANT) {
    // The captured pawn is beside the capturing pawn, not on the target square. Flipping bit 3
    // of the square index swaps ranks 5 and 6, and ranks 3 and 4, which is the step needed.
    facts.captured_sq = Square(target.index() ^ 8);
    facts.captured = piece_at(facts.captured_sq);
  } else if (piece_at(target) != Piece::NONE) {
    facts.captured_sq = target;
    facts.captured = piece_at(target);
  }

  if (move.typeOf() == Move::PROMOTION) facts.promotion = Piece(move.promotionType(), us);
  return facts;
}

std::uint64_t Position::key() const {
  return board_.hash();
}

std::string Position::fen() const {
  return board_.getFen();
}

Color Position::side_to_move() const {
  return board_.sideToMove();
}

Piece Position::piece_at(Square sq) const {
  return board_.at(sq);
}

bool Position::in_check() const {
  return board_.inCheck();
}

void Position::legal_moves(MoveList& out) const {
  chess::movegen::legalmoves(out, board_);
}

void Position::legal_tactical_moves(MoveList& out) const {
  using chess::movegen;
  const Color us = side_to_move();

  // Capturing promotions come in all four kinds, so three of each four are dropped here.
  MoveList captures;
  movegen::legalmoves<movegen::MoveGenType::CAPTURE>(captures, board_);
  out.clear();
  const auto keep = [&out](Move move) {
    if (move.typeOf() != Move::PROMOTION || move.promotionType() == PieceType::QUEEN) out.add(move);
  };
  for (const Move move : captures) keep(move);

  // The library counts a promotion on an empty square as a quiet move. Few positions have a pawn
  // that could promote, so testing for one first saves the second call at most nodes.
  const chess::Bitboard seventh = chess::Rank::rank(chess::Rank::RANK_7, us).bb();
  if ((board_.pieces(PieceType::PAWN, us) & seventh).empty()) return;
  // A separate list, because the library clears the one it is given.
  MoveList pawn_moves;
  movegen::legalmoves<movegen::MoveGenType::QUIET>(pawn_moves, board_, chess::PieceGenType::PAWN);
  for (const Move move : pawn_moves) {
    if (move.typeOf() == Move::PROMOTION) keep(move);
  }
}

bool Position::is_repetition(int ply) const {
  // The library compares the pieces as well as the keys, so a key collision cannot produce a
  // false draw. It looks back only as far as the last capture or pawn move.
  if (!board_.isRepetition(1)) return false;

  // It does not say where the earlier position is, so find the latest one with this key. The
  // same side must be to move, hence steps of 2. The scan stays inside played_ because a match
  // is known to exist.
  std::size_t distance = 2;
  while (played_[played_.size() - distance].key != key()) distance += 2;

  // The root lies `ply` plies back, so a smaller distance is a point after it. If the latest
  // occurrence is not after the root, none is, and only a threefold repetition counts.
  if (static_cast<int>(distance) < ply) return true;
  return board_.isRepetition(2);
}

bool Position::occurred_before() const {
  return board_.isRepetition(1);
}

bool Position::is_insufficient_material() const {
  return board_.isInsufficientMaterial();
}

int Position::halfmove_clock() const {
  return static_cast<int>(board_.halfMoveClock());
}

// Translates castling from the library's e1h1 to UCI's e1g1.
std::string Position::to_uci(Move move) {
  return chess::uci::moveToUci(move);
}

std::optional<Move> Position::parse_uci(std::string_view text) const {
  // The library's uciToMove builds a move without checking that it is legal. Comparing with the
  // text of each legal move rejects illegal and malformed input alike. This runs once per move
  // of a UCI position command, never in search, so its speed does not matter.
  MoveList moves;
  legal_moves(moves);
  for (const Move move : moves) {
    if (to_uci(move) == text) return move;
  }
  return std::nullopt;
}

}  // namespace engine
