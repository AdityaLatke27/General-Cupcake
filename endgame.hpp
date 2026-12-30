// Opening book (Polyglot .bin format) and Syzygy endgame tablebases (probed with Fathom, MIT).
// Both are optional: without the files the engine plays exactly as before.
#pragma once
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include "chess.hpp"
#include "fathom/tbprobe.h"

namespace book {
struct Entry { uint64_t key; uint16_t move, weight; };
inline std::vector<Entry> entries;   // sorted by key, as stored in the file

inline bool load(const std::string& path) {
    entries.clear();
    std::ifstream in(path, std::ios::binary);
    unsigned char b[16];              // big endian: key 8, move 2, weight 2, learn 4
    while (in.read(reinterpret_cast<char*>(b), 16)) {
        uint64_t key = 0;
        for (int i = 0; i < 8; ++i) key = key << 8 | b[i];
        entries.push_back({key, uint16_t(b[8] << 8 | b[9]), uint16_t(b[10] << 8 | b[11])});
    }
    return !entries.empty();
}

// A book move for this position, picked in proportion to its weight, or NO_MOVE.
inline chess::Move probe(const chess::Board& board) {
    using namespace chess;
    static std::mt19937 rng{std::random_device{}()};
    const uint64_t key = board.hash();   // chess-library uses the Polyglot Zobrist keys
    size_t lo = 0, hi = entries.size();
    while (lo < hi) { size_t mid = (lo + hi) / 2; if (entries[mid].key < key) lo = mid + 1; else hi = mid; }

    Movelist legal;
    movegen::legalmoves(legal, board);
    Move chosen{Move::NO_MOVE};
    uint32_t total = 0;
    for (size_t i = lo; i < entries.size() && entries[i].key == key; ++i) {
        const Entry& e = entries[i];
        int to = e.move & 63, from = e.move >> 6 & 63, promo = e.move >> 12 & 7;
        for (int j = 0; j < legal.size(); ++j) {
            Move m = legal[j];
            int p = m.typeOf() == Move::PROMOTION ? static_cast<int>(m.promotionType()) : 0;
            if (m.from().index() != from || m.to().index() != to || p != promo || !e.weight) continue;
            total += e.weight;
            if (rng() % total < e.weight) chosen = m;
        }
    }
    return chosen;
}
}  // namespace book

namespace syzygy {
inline bool init(const std::string& path) { return tb_init(path.c_str()) && TB_LARGEST > 0; }

inline bool covers(const chess::Board& board) {
    return TB_LARGEST && board.occ().count() <= int(TB_LARGEST) && board.castlingRights().isEmpty();
}

#define TB_POSITION(b)                                                                        \
    b.us(chess::Color::WHITE).getBits(), b.us(chess::Color::BLACK).getBits(),                 \
    b.pieces(chess::PieceType::KING).getBits(), b.pieces(chess::PieceType::QUEEN).getBits(),  \
    b.pieces(chess::PieceType::ROOK).getBits(), b.pieces(chess::PieceType::BISHOP).getBits(), \
    b.pieces(chess::PieceType::KNIGHT).getBits(), b.pieces(chess::PieceType::PAWN).getBits()

inline unsigned epSquare(const chess::Board& b) {
    return b.enpassantSq() == chess::Square::NO_SQ ? 0 : b.enpassantSq().index();
}

// Win / draw / loss inside the search: +1, 0, -1. Only valid right after a capture or pawn move.
// Wins that the 50-move rule turns into draws count as draws.
inline bool wdl(const chess::Board& b, int& result) {
    if (b.halfMoveClock() != 0 || !covers(b)) return false;
    unsigned r = tb_probe_wdl(TB_POSITION(b), 0, 0, epSquare(b), b.sideToMove() == chess::Color::WHITE);
    if (r == TB_RESULT_FAILED) return false;
    result = r == TB_WIN ? 1 : r == TB_LOSS ? -1 : 0;
    return true;
}

// The best move at the root, using distance-to-zeroing tables. Call from one thread only.
inline chess::Move root(const chess::Board& b, int& result) {
    using namespace chess;
    if (!covers(b)) return Move(Move::NO_MOVE);
    unsigned r = tb_probe_root(TB_POSITION(b), b.halfMoveClock(), 0, epSquare(b),
                               b.sideToMove() == Color::WHITE, nullptr);
    if (r == TB_RESULT_FAILED || r == TB_RESULT_CHECKMATE || r == TB_RESULT_STALEMATE)
        return Move(Move::NO_MOVE);
    result = TB_GET_WDL(r) == TB_WIN ? 1 : TB_GET_WDL(r) == TB_LOSS ? -1 : 0;
    const int from = TB_GET_FROM(r), to = TB_GET_TO(r), tbPromo = TB_GET_PROMOTES(r);
    const int promo = tbPromo ? 5 - tbPromo : 0;   // Fathom: 1=Q..4=N, chess-library: 1=N..4=Q
    Movelist legal;
    movegen::legalmoves(legal, b);
    for (int i = 0; i < legal.size(); ++i) {
        Move m = legal[i];
        int p = m.typeOf() == Move::PROMOTION ? static_cast<int>(m.promotionType()) : 0;
        if (m.from().index() == from && m.to().index() == to && p == promo) return m;
    }
    return Move(Move::NO_MOVE);
}
}  // namespace syzygy
