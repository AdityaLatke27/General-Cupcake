// Small NNUE-style network: (768 -> 256) x 2 perspectives -> 1. Made by nnue/train.py.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include "chess.hpp"

namespace nnue {
constexpr int H = 256, QA = 255, QB = 64, SCALE = 400;

struct Network {
    int16_t ftWeights[768][H];
    int16_t ftBias[H];
    int16_t outWeights[2 * H];
    int32_t outBias;
    bool loaded = false;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        char magic[4];
        int32_t hidden = 0;
        if (!f.read(magic, 4) || std::memcmp(magic, "CBN1", 4) != 0) return false;
        if (!f.read(reinterpret_cast<char*>(&hidden), 4) || hidden != H) return false;
        f.read(reinterpret_cast<char*>(ftWeights), sizeof ftWeights);
        f.read(reinterpret_cast<char*>(ftBias), sizeof ftBias);
        f.read(reinterpret_cast<char*>(outWeights), sizeof outWeights);
        f.read(reinterpret_cast<char*>(&outBias), sizeof outBias);
        return loaded = static_cast<bool>(f);
    }
};

// Hidden layer values, updated only for pieces that changed since the last call.
struct Accumulator {
    int16_t v[2][H];
    uint64_t seen[12];

    void reset(const Network& net) {
        for (int p = 0; p < 2; ++p) std::memcpy(v[p], net.ftBias, sizeof v[p]);
        std::memset(seen, 0, sizeof seen);
    }

    template <int Sign>
    void apply(const Network& net, int color, int type, int sq) {
        const int16_t* white = net.ftWeights[color * 384 + type * 64 + sq];
        const int16_t* black = net.ftWeights[(1 - color) * 384 + type * 64 + (sq ^ 56)];
        for (int i = 0; i < H; ++i) v[0][i] += Sign * white[i];
        for (int i = 0; i < H; ++i) v[1][i] += Sign * black[i];
    }

    int evaluate(const Network& net, const chess::Board& board) {
        using chess::Color;
        using chess::PieceType;
        for (int c = 0; c < 2; ++c)
            for (int t = 0; t < 6; ++t) {
                uint64_t now = board.pieces(PieceType(static_cast<PieceType::underlying>(t)),
                                            c == 0 ? Color::WHITE : Color::BLACK).getBits();
                uint64_t added = now & ~seen[c * 6 + t], removed = seen[c * 6 + t] & ~now;
                seen[c * 6 + t] = now;
                while (added) apply<1>(net, c, t, chess::Bitboard(added).lsb()), added &= added - 1;
                while (removed) apply<-1>(net, c, t, chess::Bitboard(removed).lsb()), removed &= removed - 1;
            }
        int us = board.sideToMove() == Color::WHITE ? 0 : 1;
        int32_t sum = 0;
        for (int side = 0; side < 2; ++side) {
            const int16_t* acc = v[side == 0 ? us : 1 - us];
            const int16_t* w = net.outWeights + side * H;
            for (int i = 0; i < H; ++i)
                sum += std::min<int16_t>(std::max<int16_t>(acc[i], 0), QA) * w[i];
        }
        int64_t cp = (int64_t(sum) + net.outBias) * SCALE / (QA * QB);
        return static_cast<int>(std::max<int64_t>(-20000, std::min<int64_t>(20000, cp)));
    }
};
}  // namespace nnue
