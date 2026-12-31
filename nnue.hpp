// Small NNUE-style network: (768 -> 256 or 512) x 2 perspectives -> 1. Made by nnue/train.py.
// "CBN2" files are king-based: each side has its own set of input weights chosen by where its king
// stands (4 areas), with the board mirrored so that the king is always on files a-d.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "chess.hpp"

namespace nnue {
constexpr int MAX_H = 512, BUCKETS = 4, QA = 255, QB = 64, SCALE = 400;

struct Network {
    int H = 0;                                   // hidden size, read from the file
    bool kingBased = false;
    int version = 0;                             // changes on every load, to reset accumulators
    std::vector<int16_t> ftWeights, ftBias, outWeights;
    int32_t outBias;
    bool loaded = false;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        char magic[4];
        int32_t hidden = 0, buckets = 1;
        if (!f.read(magic, 4)) return false;
        const bool king = std::memcmp(magic, "CBN2", 4) == 0;
        if (!king && std::memcmp(magic, "CBN1", 4) != 0) return false;
        if (!f.read(reinterpret_cast<char*>(&hidden), 4) || (hidden != 256 && hidden != 512)) return false;
        if (king && (!f.read(reinterpret_cast<char*>(&buckets), 4) || buckets != BUCKETS)) return false;
        std::vector<int16_t> a(size_t(768) * buckets * hidden), b(hidden), c(2 * hidden);
        int32_t bias = 0;
        for (auto* v : {&a, &b, &c}) f.read(reinterpret_cast<char*>(v->data()), v->size() * 2);
        f.read(reinterpret_cast<char*>(&bias), sizeof bias);
        if (!f) return false;                    // keep the old network if the file is bad
        H = hidden; kingBased = king; ++version;
        ftWeights.swap(a); ftBias.swap(b); outWeights.swap(c); outBias = bias;
        return loaded = true;
    }
};

// Hidden layer values, updated only for pieces that changed since the last call. Each side keeps one
// copy per (king area, mirrored) pair, so a king move switches copies instead of starting again.
struct Accumulator {
    struct Half {
        int16_t v[MAX_H];
        uint64_t seen[12];
    };
    Half half[2][2 * BUCKETS];
    int version = 0;

    void reset(const Network& net) {
        version = net.version;
        for (auto& side : half)
            for (Half& h : side) {
                std::memcpy(h.v, net.ftBias.data(), net.H * sizeof(int16_t));
                std::memset(h.seen, 0, sizeof h.seen);
            }
    }

    int evaluate(const Network& net, const chess::Board& board) {
        if (version != net.version) reset(net);
        return net.H == 512 ? run<512>(net, board) : run<256>(net, board);
    }

    // bring one side's copy up to date; side 0 = White's view, 1 = Black's view
    template <int H>
    const int16_t* update(const Network& net, const chess::Board& board, int side) {
        using chess::Color;
        using chess::PieceType;
        int bucket = 0, mirror = 0;
        if (net.kingBased) {
            int king = chess::Bitboard(board.pieces(PieceType::KING, side == 0 ? Color::WHITE : Color::BLACK)).lsb();
            if (side) king ^= 56;
            if ((king & 7) >= 4) mirror = 7, king ^= 7;
            const int rank = king >> 3;
            bucket = rank == 0 ? (king & 7) >= 2 : rank == 1 ? 2 : 3;
        }
        Half& h = half[side][2 * bucket + (mirror != 0)];
        const int flip = (side ? 56 : 0) ^ mirror;
        for (int c = 0; c < 2; ++c)
            for (int t = 0; t < 6; ++t) {
                uint64_t now = board.pieces(PieceType(static_cast<PieceType::underlying>(t)),
                                            c == 0 ? Color::WHITE : Color::BLACK).getBits();
                uint64_t added = now & ~h.seen[c * 6 + t], removed = h.seen[c * 6 + t] & ~now;
                h.seen[c * 6 + t] = now;
                const int base = bucket * 768 + (c != side) * 384 + t * 64;
                while (added) {
                    const int16_t* w = net.ftWeights.data() + size_t(base + (chess::Bitboard(added).lsb() ^ flip)) * H;
                    for (int i = 0; i < H; ++i) h.v[i] += w[i];
                    added &= added - 1;
                }
                while (removed) {
                    const int16_t* w = net.ftWeights.data() + size_t(base + (chess::Bitboard(removed).lsb() ^ flip)) * H;
                    for (int i = 0; i < H; ++i) h.v[i] -= w[i];
                    removed &= removed - 1;
                }
            }
        return h.v;
    }

    // the size is fixed at compile time here, so the loops vectorise well
    template <int H>
    int run(const Network& net, const chess::Board& board) {
        const int16_t* views[2] = {update<H>(net, board, 0), update<H>(net, board, 1)};
        int us = board.sideToMove() == chess::Color::WHITE ? 0 : 1;
        int32_t sum = 0;
        for (int side = 0; side < 2; ++side) {
            const int16_t* acc = views[side == 0 ? us : 1 - us];
            const int16_t* w = net.outWeights.data() + side * H;
            for (int i = 0; i < H; ++i)
                sum += std::min<int16_t>(std::max<int16_t>(acc[i], 0), QA) * w[i];
        }
        int64_t cp = (int64_t(sum) + net.outBias) * SCALE / (QA * QB);
        return static_cast<int>(std::max<int64_t>(-20000, std::min<int64_t>(20000, cp)));
    }
};
}  // namespace nnue
