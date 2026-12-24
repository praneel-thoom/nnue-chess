// INV-D1 and INV-D2 for the 32-byte training record (src/datagen/format.hpp).
//
// INV-D1: encode(decode(r)) == r, the decoded FEN equals the source FEN, and the C++ and Python
// decoders agree on the shared fixture tests/data/format_fixture.{fen,bin}. The .fen file holds
// one line per record, "<fen>;<score>;<result>;<game id>", with every FEN written exactly as
// Position::fen() writes it; the .bin file holds the 32-byte records in the same order.
// train/tests/test_format.py checks the same fixture both ways from Python, and the fixture was
// written by the Python encoder, so this file checks the C++ encoder against it.
//
// Two records are also written out byte by byte below, from the layout table alone, so that the
// layout itself is pinned even if both encoders shared a mistake.
#include "datagen/format.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "board/position.hpp"
#include "support/random_games.hpp"

namespace engine::datagen {
namespace {

Position from_fen(const std::string& fen) {
  const auto pos = Position::from_fen(fen);
  EXPECT_TRUE(pos.has_value()) << fen;
  return pos.has_value() ? *pos : Position::startpos();
}

// The startpos board after 1. Nf3 Nf6 2. Ng1 Ng8: all 32 pieces, so every pieces byte is used.
const char* const kHandFenA = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3";
const Labels kHandLabelsA{25, Result::kDraw, 0x1234};
const Record kHandBytesA = {
    // occupancy: ranks 1, 2, 7 and 8 = 0xFFFF00000000FFFF
    0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF,
    // a1-h1 white R N B Q K B N R = 3 1 2 4 5 2 1 3, low nibble first: 0x13 0x42 0x25 0x31
    0x13, 0x42, 0x25, 0x31,
    // a2-h2 white pawns = 0, eight nibbles
    0x00, 0x00, 0x00, 0x00,
    // a7-h7 black pawns = 6
    0x66, 0x66, 0x66, 0x66,
    // a8-h8 black r n b q k b n r = 9 7 8 10 11 8 7 9
    0x79, 0xA8, 0x8B, 0x97,
    // state: white to move (0), castling KQkq (bits 1-4 = 0x1E), no en passant, halfmove 4
    // (4 << 9 = 0x0800): 0x081E
    0x1E, 0x08,
    // score +25 = 0x0019
    0x19, 0x00,
    // result: draw
    0x01,
    // fullmove 3
    0x03,
    // game id 0x1234
    0x34, 0x12};

// Black to move with en passant on e3, a negative score and unused piece nibbles.
const char* const kHandFenB = "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 37";
const Labels kHandLabelsB{-150, Result::kBlackWins, 0xBEEF};
const Record kHandBytesB = {
    // occupancy: e1 = 4, d4 = 27, e4 = 28, e8 = 60 -> 0x1000000018000010
    0x10, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x10,
    // e1 white K = 5, d4 black p = 6, e4 white P = 0, e8 black k = 11: 0x65 0xB0, then zeros
    0x65, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    // state: black to move (1), no castling, en passant file e = 4, stored 5 (5 << 5 = 0xA0),
    // halfmove 0: 0x00A1
    0xA1, 0x00,
    // score -150 = 0xFF6A as int16
    0x6A, 0xFF,
    // result: black wins
    0x00,
    // fullmove 37
    0x25,
    // game id 0xBEEF
    0xEF, 0xBE};

TEST(Format, HandWrittenBytesEncode) {
  EXPECT_EQ(encode(from_fen(kHandFenA), kHandLabelsA), kHandBytesA);
  EXPECT_EQ(encode(from_fen(kHandFenB), kHandLabelsB), kHandBytesB);
}

TEST(Format, HandWrittenBytesDecode) {
  const auto a = decode(kHandBytesA);
  ASSERT_TRUE(a.has_value());
  EXPECT_EQ(a->fen, kHandFenA);
  EXPECT_EQ(a->labels, kHandLabelsA);
  const auto b = decode(kHandBytesB);
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(b->fen, kHandFenB);
  EXPECT_EQ(b->labels, kHandLabelsB);
}

struct FixtureLine {
  std::string fen;
  Labels labels;
};

std::vector<FixtureLine> read_fixture_fen() {
  std::ifstream in(NNUE_TEST_DATA_DIR "/format_fixture.fen");
  EXPECT_TRUE(in.good()) << "cannot open format_fixture.fen";
  std::vector<FixtureLine> lines;
  std::string line;
  while (std::getline(in, line)) {
    std::stringstream fields(line);
    std::string fen, score, result, game_id;
    std::getline(fields, fen, ';');
    std::getline(fields, score, ';');
    std::getline(fields, result, ';');
    std::getline(fields, game_id, ';');
    lines.push_back({fen,
                     {std::stoi(score), static_cast<Result>(std::stoi(result)),
                      static_cast<std::uint16_t>(std::stoi(game_id))}});
  }
  return lines;
}

std::vector<Record> read_fixture_bin() {
  std::ifstream in(NNUE_TEST_DATA_DIR "/format_fixture.bin", std::ios::binary);
  EXPECT_TRUE(in.good()) << "cannot open format_fixture.bin";
  const std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  EXPECT_EQ(bytes.size() % kRecordBytes, 0u);
  std::vector<Record> records(bytes.size() / kRecordBytes);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    records[i / kRecordBytes][i % kRecordBytes] = static_cast<std::uint8_t>(bytes[i]);
  }
  return records;
}

// C++ against the fixture, both ways: encoding each FEN gives the stored bytes, and decoding each
// stored record gives the FEN and labels (INV-D1).
TEST(Format, FixtureBothWays) {
  const auto lines = read_fixture_fen();
  const auto records = read_fixture_bin();
  ASSERT_FALSE(lines.empty());
  ASSERT_EQ(lines.size(), records.size());
  for (std::size_t i = 0; i < lines.size(); ++i) {
    SCOPED_TRACE("fixture line " + std::to_string(i + 1) + ": " + lines[i].fen);
    const Position pos = from_fen(lines[i].fen);
    ASSERT_EQ(pos.fen(), lines[i].fen) << "fixture FENs must be written as fen() writes them";
    EXPECT_EQ(encode(pos, lines[i].labels), records[i]);
    const auto decoded = decode(records[i]);
    ASSERT_TRUE(decoded.has_value());
    EXPECT_EQ(decoded->fen, lines[i].fen);
    EXPECT_EQ(decoded->labels, lines[i].labels);
    EXPECT_EQ(encode(from_fen(decoded->fen), decoded->labels), records[i]);
  }
}

// Guards the fixture against edits that drop a case the format must handle.
TEST(Format, FixtureCoversTheHandChosenCases) {
  std::set<std::string> castling;
  bool full_board = false, ep_white = false, ep_black = false, halfmove_0 = false,
       halfmove_99 = false, promoted = false;
  for (const auto& line : read_fixture_fen()) {
    std::stringstream fields(line.fen);
    std::string board, stm, rights, ep, halfmove, fullmove;
    fields >> board >> stm >> rights >> ep >> halfmove >> fullmove;
    castling.insert(rights);
    full_board |= from_fen(line.fen).raw().occ().count() == 32;
    ep_white |= ep != "-" && stm == "w";
    ep_black |= ep != "-" && stm == "b";
    halfmove_0 |= halfmove == "0";
    halfmove_99 |= halfmove == "99";
    const Position pos = from_fen(line.fen);
    for (const Color side : {Color::WHITE, Color::BLACK}) {
      const auto& b = pos.raw();
      promoted |= b.pieces(PieceType::QUEEN, side).count() > 1 ||
                  b.pieces(PieceType::ROOK, side).count() > 2 ||
                  b.pieces(PieceType::BISHOP, side).count() > 2 ||
                  b.pieces(PieceType::KNIGHT, side).count() > 2;
    }
  }
  EXPECT_EQ(castling.size(), 16u) << "every subset of KQkq, '-' included";
  EXPECT_TRUE(full_board);
  EXPECT_TRUE(ep_white);
  EXPECT_TRUE(ep_black);
  EXPECT_TRUE(halfmove_0);
  EXPECT_TRUE(halfmove_99);
  EXPECT_TRUE(promoted);
}

// INV-D1 along seeded random games, null moves included, from positions with castling, en
// passant and promotions.
TEST(Format, RoundTripAlongRandomGames) {
  int positions = 0;
  testing::for_each_random_game(4, [&](Position& start, std::uint64_t seed) {
    testing::play_random_game(start, seed, [&](Position& pos) {
      const Labels labels{static_cast<int>(pos.key() % 20001) - 10000, Result::kWhiteWins,
                          static_cast<std::uint16_t>(pos.key())};
      const auto record = encode(pos, labels);
      ASSERT_TRUE(record.has_value()) << pos.fen();
      const auto decoded = decode(*record);
      ASSERT_TRUE(decoded.has_value()) << pos.fen();
      ASSERT_EQ(decoded->fen, pos.fen());
      ASSERT_EQ(decoded->labels, labels);
      ASSERT_EQ(encode(from_fen(decoded->fen), decoded->labels), record);
      ++positions;
    });
  });
  EXPECT_GT(positions, 1000);
}

// INV-D2 at the format layer: the score and result are stored as given, whichever side is to
// move. Conversion from the side to move is the writer's job.
//
// Each case has a single castling right, so state byte 24 also pins that right's bit on its own
// (bit 0 side to move, bits 1-4 K Q k q), independent of the encoders and the fixture.
TEST(Format, ScoreAndResultDoNotDependOnSideToMove) {
  struct Case {
    const char* board_and_rights;  // the FEN up to the side to move, then the castling field
    std::uint8_t state_white;      // byte 24 with White to move; Black to move sets bit 0
  };
  const Case cases[] = {
      {"4k3/8/8/8/8/8/8/4K2R K", 0x02},
      {"4k3/8/8/8/8/8/8/R3K3 Q", 0x04},
      {"4k2r/8/8/8/8/8/8/4K3 k", 0x08},
      {"r3k3/8/8/8/8/8/8/4K3 q", 0x10},
  };
  const Labels labels{-321, Result::kWhiteWins, 7};
  for (const Case& c : cases) {
    const std::string text = c.board_and_rights;
    const std::size_t space = text.find(' ');
    const std::string board = text.substr(0, space);
    const std::string rights = text.substr(space + 1);
    SCOPED_TRACE(text);
    const auto white = encode(from_fen(board + " w " + rights + " - 0 30"), labels);
    const auto black = encode(from_fen(board + " b " + rights + " - 0 30"), labels);
    ASSERT_TRUE(white.has_value());
    ASSERT_TRUE(black.has_value());
    EXPECT_EQ((*white)[24], c.state_white);
    EXPECT_EQ((*black)[24], c.state_white | 0x01);
    EXPECT_EQ((*white)[25], 0x00);  // halfmove 0, no en passant
    EXPECT_EQ((*black)[25], 0x00);
    for (const std::size_t byte : {26u, 27u, 28u}) {
      EXPECT_EQ((*white)[byte], (*black)[byte]) << "byte " << byte;
    }
    EXPECT_EQ((*white)[26], 0xBF);  // -321 = 0xFEBF
    EXPECT_EQ((*white)[27], 0xFE);
    EXPECT_EQ((*white)[28], 2);
  }
}

TEST(Format, EncodeRejectsValuesOutsideTheLayout) {
  const Labels ok{0, Result::kDraw, 0};
  EXPECT_TRUE(encode(from_fen("4k3/8/8/8/8/8/8/4K3 w - - 127 255"), ok).has_value());
  EXPECT_FALSE(encode(from_fen("4k3/8/8/8/8/8/8/4K3 w - - 128 255"), ok).has_value());
  EXPECT_FALSE(encode(from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 256"), ok).has_value());
  const Position pos = from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  EXPECT_TRUE(encode(pos, {32767, Result::kDraw, 0}).has_value());
  EXPECT_TRUE(encode(pos, {-32768, Result::kDraw, 0}).has_value());
  EXPECT_FALSE(encode(pos, {32768, Result::kDraw, 0}).has_value());
  EXPECT_FALSE(encode(pos, {-32769, Result::kDraw, 0}).has_value());
  EXPECT_FALSE(encode(pos, {0, static_cast<Result>(3), 0}).has_value());
}

TEST(Format, DecodeRejectsMalformedRecords) {
  ASSERT_TRUE(decode(kHandBytesA).has_value());
  ASSERT_TRUE(decode(kHandBytesB).has_value());

  Record r = kHandBytesB;
  r[10] = 0x01;  // a nibble past the fourth piece
  EXPECT_FALSE(decode(r).has_value()) << "unused nibble";

  r = kHandBytesB;
  r[8] = 0x6C;  // first piece code 12
  EXPECT_FALSE(decode(r).has_value()) << "piece code 12";

  r = kHandBytesB;
  r[8] = 0x6F;  // first piece code 15
  EXPECT_FALSE(decode(r).has_value()) << "piece code 15";

  r = kHandBytesB;
  r[24] = 0x21;  // en passant field 9 (bits 5-8 = 0b1001)
  r[25] = 0x01;
  EXPECT_FALSE(decode(r).has_value()) << "en passant field 9";

  r = kHandBytesB;
  r[28] = 3;
  EXPECT_FALSE(decode(r).has_value()) << "result 3";

  r = kHandBytesB;
  r[29] = 0;
  EXPECT_FALSE(decode(r).has_value()) << "fullmove 0";

  r = kHandBytesA;
  r[2] = 0x01;  // a 33rd occupied square (a3)
  EXPECT_FALSE(decode(r).has_value()) << "33 occupied squares";
}

}  // namespace
}  // namespace engine::datagen
