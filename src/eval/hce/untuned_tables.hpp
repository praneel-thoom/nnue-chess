// The piece-square tables of the handcrafted evaluation before tuning (docs/decisions.md D-019).
// The engine plays with the tuned ones in pst_tables.hpp. These are the other side of the match
// between the two, chosen with the UCI option TunedHCE=false, and go with that option (D-048).
//
// The tables are written for this project. None is taken from a published source. Each one is
// produced by the formula below from a stated design rule, so the numbers can be regenerated and
// reviewed without trusting the file. The values are untuned on purpose. They must stay the ones
// the engine had before the tuning, so a unit test pins their hash
// (HceTables.UntunedValuesAreFrozen).
//
// Conventions. Values are centipawns, from the point of view of the piece's owner. Each table has
// 64 entries indexed i = 8 * r + f, seen from the piece's own side:
//   f  file, 0 to 7 for a to h
//   r  relative rank, 0 to 7, where 0 is the piece's own back rank (rank 1 for White, 8 for Black)
// A white piece on square s (a1 = 0) reads entry s, a black piece entry s ^ 56, which mirrors the
// ranks. So each table below is printed with the back rank in the first row: it looks upside down
// next to a diagram from White's side.
//
// Derived quantities:
//   df   = f <= 3 ? 3 - f : f - 4     0 on the d and e files, 3 on the a and h files
//   dr   = r <= 3 ? 3 - r : r - 4
//   man  = df + dr                    0 to 6, king steps along files and ranks to the centre four
//   cheb = max(df, dr)                0 to 3, the ring around the centre; 3 is the rim
//   rim  = (df == 3 || dr == 3)
//   mob  = 13 - 2 * cheb              squares a bishop attacks on an empty board (7 to 13)
// Every formula uses df, never f, so every table is symmetric between the queenside and the
// kingside. This is a deliberate simplification: both castling sides are treated alike.
//
// Rules and formulas:
//   Pawn mg    P1: a pawn gains value as it advances, faster near promotion. P2: d and e pawns on
//              the 4th and 5th ranks control the centre; c and f pawns there help less. Ranks 1
//              and 8 cannot hold a pawn and are 0.
//              r in {0, 7}: 0, else 2 * (r - 1)^2 + (r in {3, 4} ? 5 * max(0, 2 - df) : 0)
//   Pawn eg    P1 with a larger weight, since promotion decides more games with fewer pieces left.
//              r in {0, 7}: 0, else 4 * (r - 1)^2
//   Knight mg  N1: a knight reaches more squares nearer the centre. N2: a knight on the rim loses a
//              further amount.
//              15 - 5 * man - 10 * rim
//   Knight eg  N1 and N2 with smaller weights.
//              10 - 4 * man - 5 * rim
//   Bishop mg  B1: a bishop's value grows with the length of its diagonals (mob). B2: a bishop
//              still on its own back rank is undeveloped.
//              3 * (mob - 7) - 10 * (r == 0)
//   Bishop eg  B1 with a smaller weight; development no longer matters.
//              2 * (mob - 7)
//   Rook mg    R1: a rook on the 7th rank attacks pawns on their start squares and confines the
//              king. R2: the d and e files are opened first by central pawn exchanges.
//              20 * (r == 6) + 5 * (df == 0)
//   Rook eg    R1 with a smaller weight. A rook's range on an empty board does not depend on its
//              square, so there is no centre term.
//              10 * (r == 6)
//   Queen mg   Q1: mild centralisation, small because a central queen is exposed to minor pieces.
//              2 * (3 - cheb)
//   Queen eg   Q1 with a larger weight: with fewer attackers the queen's range counts more.
//              5 * (3 - cheb)
//   King mg    K1: on the back rank the king is sheltered behind its pawns on the wings: best on
//              the b and g files where castling puts it, then a and h, then c and f, worst on d
//              and e. K2: each rank off the back rank costs 20, up to three ranks.
//              W[df] - 20 * min(r, 3), with W = {-10, 0, 20, 10} for df = 0, 1, 2, 3
//   King eg    K3: in the endgame the king is an active piece and belongs in the centre.
//              30 - 10 * man
#pragma once

#include <array>

namespace engine::pst::untuned {

using Table = std::array<int, 64>;

// clang-format off
inline constexpr Table kPawnMg = {
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       2,    2,    2,    2,    2,    2,    2,    2,
       8,    8,   13,   18,   18,   13,    8,    8,
      18,   18,   23,   28,   28,   23,   18,   18,
      32,   32,   32,   32,   32,   32,   32,   32,
      50,   50,   50,   50,   50,   50,   50,   50,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr Table kPawnEg = {
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       4,    4,    4,    4,    4,    4,    4,    4,
      16,   16,   16,   16,   16,   16,   16,   16,
      36,   36,   36,   36,   36,   36,   36,   36,
      64,   64,   64,   64,   64,   64,   64,   64,
     100,  100,  100,  100,  100,  100,  100,  100,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr Table kKnightMg = {
     -25,  -20,  -15,  -10,  -10,  -15,  -20,  -25,
     -20,   -5,    0,    5,    5,    0,   -5,  -20,
     -15,    0,    5,   10,   10,    5,    0,  -15,
     -10,    5,   10,   15,   15,   10,    5,  -10,
     -10,    5,   10,   15,   15,   10,    5,  -10,
     -15,    0,    5,   10,   10,    5,    0,  -15,
     -20,   -5,    0,    5,    5,    0,   -5,  -20,
     -25,  -20,  -15,  -10,  -10,  -15,  -20,  -25,
};
inline constexpr Table kKnightEg = {
     -19,  -15,  -11,   -7,   -7,  -11,  -15,  -19,
     -15,   -6,   -2,    2,    2,   -2,   -6,  -15,
     -11,   -2,    2,    6,    6,    2,   -2,  -11,
      -7,    2,    6,   10,   10,    6,    2,   -7,
      -7,    2,    6,   10,   10,    6,    2,   -7,
     -11,   -2,    2,    6,    6,    2,   -2,  -11,
     -15,   -6,   -2,    2,    2,   -2,   -6,  -15,
     -19,  -15,  -11,   -7,   -7,  -11,  -15,  -19,
};
inline constexpr Table kBishopMg = {
     -10,  -10,  -10,  -10,  -10,  -10,  -10,  -10,
       0,    6,    6,    6,    6,    6,    6,    0,
       0,    6,   12,   12,   12,   12,    6,    0,
       0,    6,   12,   18,   18,   12,    6,    0,
       0,    6,   12,   18,   18,   12,    6,    0,
       0,    6,   12,   12,   12,   12,    6,    0,
       0,    6,    6,    6,    6,    6,    6,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr Table kBishopEg = {
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    4,    4,    4,    4,    4,    4,    0,
       0,    4,    8,    8,    8,    8,    4,    0,
       0,    4,    8,   12,   12,    8,    4,    0,
       0,    4,    8,   12,   12,    8,    4,    0,
       0,    4,    8,    8,    8,    8,    4,    0,
       0,    4,    4,    4,    4,    4,    4,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr Table kRookMg = {
       0,    0,    0,    5,    5,    0,    0,    0,
       0,    0,    0,    5,    5,    0,    0,    0,
       0,    0,    0,    5,    5,    0,    0,    0,
       0,    0,    0,    5,    5,    0,    0,    0,
       0,    0,    0,    5,    5,    0,    0,    0,
       0,    0,    0,    5,    5,    0,    0,    0,
      20,   20,   20,   25,   25,   20,   20,   20,
       0,    0,    0,    5,    5,    0,    0,    0,
};
inline constexpr Table kRookEg = {
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
      10,   10,   10,   10,   10,   10,   10,   10,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr Table kQueenMg = {
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    2,    2,    2,    2,    2,    2,    0,
       0,    2,    4,    4,    4,    4,    2,    0,
       0,    2,    4,    6,    6,    4,    2,    0,
       0,    2,    4,    6,    6,    4,    2,    0,
       0,    2,    4,    4,    4,    4,    2,    0,
       0,    2,    2,    2,    2,    2,    2,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr Table kQueenEg = {
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    5,    5,    5,    5,    5,    5,    0,
       0,    5,   10,   10,   10,   10,    5,    0,
       0,    5,   10,   15,   15,   10,    5,    0,
       0,    5,   10,   15,   15,   10,    5,    0,
       0,    5,   10,   10,   10,   10,    5,    0,
       0,    5,    5,    5,    5,    5,    5,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr Table kKingMg = {
      10,   20,    0,  -10,  -10,    0,   20,   10,
     -10,    0,  -20,  -30,  -30,  -20,    0,  -10,
     -30,  -20,  -40,  -50,  -50,  -40,  -20,  -30,
     -50,  -40,  -60,  -70,  -70,  -60,  -40,  -50,
     -50,  -40,  -60,  -70,  -70,  -60,  -40,  -50,
     -50,  -40,  -60,  -70,  -70,  -60,  -40,  -50,
     -50,  -40,  -60,  -70,  -70,  -60,  -40,  -50,
     -50,  -40,  -60,  -70,  -70,  -60,  -40,  -50,
};
inline constexpr Table kKingEg = {
     -30,  -20,  -10,    0,    0,  -10,  -20,  -30,
     -20,  -10,    0,   10,   10,    0,  -10,  -20,
     -10,    0,   10,   20,   20,   10,    0,  -10,
       0,   10,   20,   30,   30,   20,   10,    0,
       0,   10,   20,   30,   30,   20,   10,    0,
     -10,    0,   10,   20,   20,   10,    0,  -10,
     -20,  -10,    0,   10,   10,    0,  -10,  -20,
     -30,  -20,  -10,    0,    0,  -10,  -20,  -30,
};
// clang-format on

// Indexed by PieceType: pawn, knight, bishop, rook, queen, king.
inline constexpr std::array<Table, 6> kMidgame = {kPawnMg, kKnightMg, kBishopMg,
                                                  kRookMg, kQueenMg,  kKingMg};
inline constexpr std::array<Table, 6> kEndgame = {kPawnEg, kKnightEg, kBishopEg,
                                                  kRookEg, kQueenEg,  kKingEg};

}  // namespace engine::pst::untuned
