// CHESSBOT C++ - UCI engine. Move generation: Disservin's chess-library (chess.hpp).
// Build:  g++ -O3 -march=native -std=c++17 -pthread chessbot.cpp -o chessbot
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "chess.hpp"
#include "nnue.hpp"
#include "endgame.hpp"

using namespace chess;

constexpr int MATE = 30000, MATE_BOUND = 29000, INF = 32000, MAX_PLY = 100;
constexpr int TB_SCORE = 28000;   // tablebase win: above any evaluation, below a found mate

// ---------- evaluation (same as Python v2) ----------
// Tables are written as you see the board: rank 8 first, from White's side.
const int PAWN_MG[64] = {
  0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10, 5,5,10,25,25,10,5,5,
  0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5, 5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0};
const int PAWN_EG[64] = {
  0,0,0,0,0,0,0,0, 90,90,90,90,90,90,90,90, 60,60,60,60,60,60,60,60, 35,35,35,35,35,35,35,35,
  20,20,20,20,20,20,20,20, 10,10,10,10,10,10,10,10, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0};
const int KNIGHT_T[64] = {
  -50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40, -30,0,10,15,15,10,0,-30,
  -30,5,15,20,20,15,5,-30, -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30,
  -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50};
const int BISHOP_T[64] = {
  -20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,10,10,5,0,-10,
  -10,5,5,10,10,5,5,-10, -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10,
  -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20};
const int ROOK_T[64] = {
  0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5,
  -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0};
const int QUEEN_T[64] = {
  -20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,5,5,5,0,-10,
  -5,0,5,5,5,5,0,-5, 0,0,5,5,5,5,0,-5, -10,5,5,5,5,5,0,-10,
  -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20};
const int KING_MG[64] = {
  -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
  -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30,
  -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10,
  20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20};
const int KING_EG[64] = {
  -50,-40,-30,-20,-20,-30,-40,-50, -30,-20,-10,0,0,-10,-20,-30, -30,-10,20,30,30,20,-10,-30,
  -30,-10,30,40,40,30,-10,-30, -30,-10,30,40,40,30,-10,-30, -30,-10,20,30,30,20,-10,-30,
  -30,-30,0,0,0,0,-30,-30, -50,-30,-30,-30,-30,-30,-30,-50};

// order: pawn, knight, bishop, rook, queen, king
const int MG_VAL[6] = {100,320,335,500,900,0};
const int EG_VAL[6] = {120,300,320,530,950,0};
const int* MG_TAB[6] = {PAWN_MG,KNIGHT_T,BISHOP_T,ROOK_T,QUEEN_T,KING_MG};
const int* EG_TAB[6] = {PAWN_EG,KNIGHT_T,BISHOP_T,ROOK_T,QUEEN_T,KING_EG};
const int PHASE[6] = {0,1,1,2,4,0};
const int PASSED[8] = {0,5,10,20,35,60,100,0};
uint64_t passedMask[2][64];

void initMasks() {
    for (int sq = 0; sq < 64; ++sq) {
        int f = sq & 7, r = sq >> 3;
        for (int nf = std::max(0, f - 1); nf <= std::min(7, f + 1); ++nf)
            for (int nr = 0; nr < 8; ++nr) {
                if (nr > r) passedMask[0][sq] |= 1ULL << (nr * 8 + nf);
                if (nr < r) passedMask[1][sq] |= 1ULL << (nr * 8 + nf);
            }
    }
}

// Finish off won endgames: drive the losing king to the edge. From White's view.
int mopUp(const Board& board, int phase, int diff) {
    if (phase > 10 || std::abs(diff) < 300) return 0;
    Color winner = diff > 0 ? Color::WHITE : Color::BLACK;
    int wk = board.kingSq(winner).index(), lk = board.kingSq(~winner).index();
    int lf = lk & 7, lr = lk >> 3;
    int edge = std::max(3 - lf, lf - 4) + std::max(3 - lr, lr - 4);
    int dist = std::abs((wk & 7) - lf) + std::abs((wk >> 3) - lr);
    int bonus = 12 * edge + 6 * (14 - dist);
    return diff > 0 ? bonus : -bonus;
}

int handEval(const Board& board) {
    int mg = 0, eg = 0, phase = 0, material[2] = {0, 0};
    uint64_t allPawns = board.pieces(PieceType::PAWN).getBits();
    for (int c = 0; c < 2; ++c) {
        Color color = c == 0 ? Color::WHITE : Color::BLACK;
        int sign = c == 0 ? 1 : -1, flip = c == 0 ? 56 : 0;
        uint64_t ownPawns = board.pieces(PieceType::PAWN, color).getBits();
        uint64_t enemyPawns = allPawns & ~ownPawns;
        for (int p = 0; p < 6; ++p) {
            Bitboard bb = board.pieces(PieceType(static_cast<PieceType::underlying>(p)), color);
            while (bb) {
                int sq = bb.pop();
                int i = sq ^ flip;
                mg += sign * (MG_VAL[p] + MG_TAB[p][i]);
                eg += sign * (EG_VAL[p] + EG_TAB[p][i]);
                material[c] += MG_VAL[p];
                phase += PHASE[p];
                uint64_t file = 0x0101010101010101ULL << (sq & 7);
                if (p == 0) {
                    if (!(passedMask[c][sq] & enemyPawns)) {
                        int r = c == 0 ? sq >> 3 : 7 - (sq >> 3);
                        mg += sign * PASSED[r] / 2;
                        eg += sign * PASSED[r];
                    }
                    if (file & ownPawns & ~(1ULL << sq)) { mg -= sign * 8; eg -= sign * 12; }
                } else if (p == 3) {
                    if (!(file & ownPawns)) mg += sign * ((file & allPawns) ? 15 : 25);
                } else if (p == 5) {
                    int shield = Bitboard(attacks::king(Square(sq)).getBits() & ownPawns).count();
                    mg += sign * 10 * std::min(3, shield);
                }
            }
        }
        if (board.pieces(PieceType::BISHOP, color).count() >= 2) { mg += sign * 30; eg += sign * 45; }
    }
    phase = std::min(phase, 24);
    int score = (mg * phase + eg * (24 - phase)) / 24;

    score += mopUp(board, phase, material[0] - material[1]);
    return board.sideToMove() == Color::WHITE ? score : -score;
}

// ---------- network evaluation (used when a .nnue file is loaded) ----------
nnue::Network network;

// ---------- static exchange evaluation ----------
// True if the capture sequence started by m wins at least `threshold` for the mover.
bool see(const Board& board, Move m, int threshold) {
    if (m.typeOf() != Move::NORMAL) return 0 >= threshold;   // promotions, en passant, castling
    static const int V[7] = {100, 320, 335, 500, 900, 20000, 0};
    Square from = m.from(), to = m.to();
    int swap = V[static_cast<int>(board.at<PieceType>(to))] - threshold;
    if (swap < 0) return false;                  // even a free capture is not enough
    swap = V[static_cast<int>(board.at<PieceType>(from))] - swap;
    if (swap <= 0) return true;                  // enough even if we lose the piece

    auto bb = [&](PieceType t) { return board.pieces(t).getBits(); };
    uint64_t diag = bb(PieceType::BISHOP) | bb(PieceType::QUEEN);
    uint64_t line = bb(PieceType::ROOK) | bb(PieceType::QUEEN);
    uint64_t occ = (board.us(Color::WHITE) | board.us(Color::BLACK)).getBits();
    occ &= ~((1ULL << from.index()) | (1ULL << to.index()));
    uint64_t attackers =
        (attacks::pawn(Color::BLACK, to).getBits() & board.pieces(PieceType::PAWN, Color::WHITE).getBits())
      | (attacks::pawn(Color::WHITE, to).getBits() & board.pieces(PieceType::PAWN, Color::BLACK).getBits())
      | (attacks::knight(to).getBits() & bb(PieceType::KNIGHT))
      | (attacks::king(to).getBits() & bb(PieceType::KING))
      | (attacks::bishop(to, Bitboard(occ)).getBits() & diag)
      | (attacks::rook(to, Bitboard(occ)).getBits() & line);

    Color stm = board.sideToMove();
    bool result = true;
    while (true) {
        stm = ~stm;
        attackers &= occ;
        uint64_t mine = attackers & board.us(stm).getBits();
        if (!mine) break;
        result = !result;
        int p = 0;                               // least valuable attacker
        uint64_t set = 0;
        for (; p < 6; ++p)
            if ((set = mine & bb(PieceType(static_cast<PieceType::underlying>(p))))) break;
        if (p == 5)                              // a king may not capture into check
            return (attackers & board.us(~stm).getBits()) ? !result : result;
        if ((swap = V[p] - swap) < static_cast<int>(result)) break;
        occ &= ~(set & (~set + 1));
        if (p == 0 || p == 2 || p == 4) attackers |= attacks::bishop(to, Bitboard(occ)).getBits() & diag;
        if (p == 3 || p == 4) attackers |= attacks::rook(to, Bitboard(occ)).getBits() & line;
    }
    return result;
}

// ---------- search ----------
enum Flag : uint8_t { EXACT, LOWER, UPPER };
struct TTEntry { uint64_t key = 0; uint16_t move = 0; int16_t score = 0; int8_t depth = 0; uint8_t flag = 0; };

// Transposition table shared by all threads. Each slot stores key^data, so a half-written
// slot (two threads writing at once) simply fails to match instead of returning garbage.
struct TT {
    struct Slot { std::atomic<uint64_t> check{0}, data{0}; };
    static constexpr size_t SIZE = 1 << 22;                    // about 64 MB
    std::unique_ptr<Slot[]> slots{new Slot[SIZE]};

    void clear() {
        for (size_t i = 0; i < SIZE; ++i) { slots[i].check = 0; slots[i].data = 0; }
    }
    bool probe(uint64_t key, TTEntry& out) const {
        const Slot& s = slots[key & (SIZE - 1)];
        uint64_t d = s.data.load(std::memory_order_relaxed);
        if ((s.check.load(std::memory_order_relaxed) ^ d) != key) return false;
        out = TTEntry{key, uint16_t(d), int16_t(d >> 16), int8_t(d >> 32), uint8_t(d >> 40)};
        return true;
    }
    void store(const TTEntry& e) {
        uint64_t d = uint64_t(e.move) | uint64_t(uint16_t(e.score)) << 16
                   | uint64_t(uint8_t(e.depth)) << 32 | uint64_t(e.flag) << 40;
        Slot& s = slots[e.key & (SIZE - 1)];
        s.data.store(d, std::memory_order_relaxed);
        s.check.store(e.key ^ d, std::memory_order_relaxed);
    }
};

struct Timeout {};
using Clock = std::chrono::steady_clock;

struct Engine {
    nnue::Accumulator acc;
    struct Cached { uint64_t key; int score; };
    std::vector<Cached> evals = std::vector<Cached>(1 << 17, Cached{0, 0});   // network scores

    int evaluate(const Board& board) {
        if (!network.loaded) return handEval(board);
        Cached& slot = evals[board.hash() & (evals.size() - 1)];
        if (slot.key == board.hash()) return slot.score;
        int score = acc.evaluate(network, board);
        int phase = 0, diff = 0;
        for (int p = 0; p < 5; ++p) {
            PieceType t(static_cast<PieceType::underlying>(p));
            int w = board.pieces(t, Color::WHITE).count(), b = board.pieces(t, Color::BLACK).count();
            phase += PHASE[p] * (w + b);
            diff += MG_VAL[p] * (w - b);
        }
        // the network underrates material, so add 80% of the plain piece count on top
        int extra = mopUp(board, phase, diff) + diff * 80 / 100;
        score += board.sideToMove() == Color::WHITE ? extra : -extra;
        slot = Cached{board.hash(), score};
        return score;
    }
    std::shared_ptr<TT> tt;
    std::vector<std::unique_ptr<Engine>> helpers;              // extra search threads
    bool silent = false;
    int firstDepth = 1;

    explicit Engine(std::shared_ptr<TT> table = std::make_shared<TT>()) : tt(std::move(table)) {}

    void setThreads(int n) {
        helpers.clear();
        for (int i = 1; i < n; ++i) {
            helpers.push_back(std::make_unique<Engine>(tt));
            helpers.back()->silent = true;
            helpers.back()->firstDepth = 1 + i % 2;            // so threads don't all do the same work
        }
        resetAccumulators();
    }
    void resetAccumulators() {
        if (!network.loaded) return;
        acc.reset(network);
        for (auto& h : helpers) h->acc.reset(network);
    }
    int history[2][64][64] = {};
    Move killers[MAX_PLY + 1][2];
    Move counter[64][64] = {};                 // best quiet reply to the opponent's last move
    Move played[MAX_PLY + 2];
    std::atomic<bool> stop{false};
    Clock::time_point start, hard;
    uint64_t nodes = 0;
    Move rootMove{Move::NO_MOVE};

    void newGame() {
        tt->clear();
        for (auto& h : helpers) {
            std::memset(h->history, 0, sizeof h->history);
            std::fill(h->evals.begin(), h->evals.end(), Cached{0, 0});
        }
        std::memset(history, 0, sizeof history);
        std::fill(evals.begin(), evals.end(), Cached{0, 0});
    }
    void tick() {
        if ((++nodes & 1023) == 0 && (stop || Clock::now() >= hard)) throw Timeout{};
    }
    static int value(PieceType t) { return MG_VAL[static_cast<int>(t)]; }

    void order(const Board& board, Movelist& moves, uint16_t ttMove, int ply, int* losing = nullptr) {
        int side = board.sideToMove() == Color::WHITE ? 0 : 1;
        int scores[constants::MAX_MOVES];
        for (int i = 0; i < moves.size(); ++i) {
            Move m = moves[i];
            int s;
            if (m.move() == ttMove) s = 10000000;
            else if (board.isCapture(m)) {
                int victim = m.typeOf() == Move::ENPASSANT ? 100 : value(board.at<PieceType>(m.to()));
                s = (see(board, m, 0) ? 1000000 : -1000000)     // losing captures go last
                    + 10 * victim - value(board.at<PieceType>(m.from()));
            } else if (m.typeOf() == Move::PROMOTION) s = 900000 + value(m.promotionType());
            else if (m == killers[ply][0]) s = 800000;
            else if (m == killers[ply][1]) s = 790000;
            else if (ply && played[ply - 1].move() && m == counter[played[ply - 1].from().index()][played[ply - 1].to().index()])
                s = 780000;
            else s = history[side][m.from().index()][m.to().index()];
            scores[i] = s;
        }
        if (losing) {
            *losing = moves.size();
            for (int i = 0; i < moves.size(); ++i) if (scores[i] < -500000) --*losing;
        }
        for (int i = 1; i < moves.size(); ++i) {      // insertion sort, best first
            Move m = moves[i]; int s = scores[i], j = i - 1;
            while (j >= 0 && scores[j] < s) { moves[j + 1] = moves[j]; scores[j + 1] = scores[j]; --j; }
            moves[j + 1] = m; scores[j + 1] = s;
        }
    }

    int quiesce(Board& board, int alpha, int beta, int ply) {
        tick();
        bool inCheck = board.inCheck();
        if (ply >= MAX_PLY) return evaluate(board);
        Movelist moves;
        int best = -INF, stand = 0;
        if (inCheck) {
            movegen::legalmoves(moves, board);
            if (moves.empty()) return -MATE + ply;
        } else {
            stand = evaluate(board);
            if (stand >= beta) return stand;
            alpha = std::max(alpha, stand);
            best = stand;
            movegen::legalmoves<movegen::MoveGenType::CAPTURE>(moves, board);
        }
        int good = 0;                                // losing captures sort to the end
        order(board, moves, 0, ply, &good);
        for (int i = 0; i < moves.size(); ++i) {
            Move m = moves[i];
            if (!inCheck && i >= good) break;
            if (!inCheck && m.typeOf() != Move::PROMOTION) {
                int victim = m.typeOf() == Move::ENPASSANT ? 100 : value(board.at<PieceType>(m.to()));
                if (stand + victim + 200 <= alpha) continue;
            }
            board.makeMove(m);
            int score = -quiesce(board, -beta, -alpha, ply + 1);
            board.unmakeMove(m);
            if (score > best) {
                best = score;
                if (score > alpha) { alpha = score; if (alpha >= beta) break; }
            }
        }
        return best;
    }

    int search(Board& board, int depth, int alpha, int beta, int ply, bool canNull = true) {
        tick();
        bool inCheck = board.inCheck();
        if (ply) {
            if (board.isRepetition(1) || board.isInsufficientMaterial()) return 0;
            if (board.isHalfMoveDraw()) {
                if (inCheck) { Movelist l; movegen::legalmoves(l, board); if (l.empty()) return -MATE + ply; }
                return 0;
            }
        }
        int tb;
        if (ply && syzygy::wdl(board, tb)) return tb * (TB_SCORE - ply);
        if (inCheck && ply < MAX_PLY / 2) ++depth;
        if (depth <= 0 || ply >= MAX_PLY) return quiesce(board, alpha, beta, ply);

        uint64_t key = board.hash();
        TTEntry entry;
        uint16_t ttMove = 0;
        if (tt->probe(key, entry)) {
            ttMove = entry.move;
            if (ply && entry.depth >= depth) {
                int s = entry.score;
                if (s > MATE_BOUND) s -= ply; else if (s < -MATE_BOUND) s += ply;
                if (entry.flag == EXACT || (entry.flag == LOWER && s >= beta)
                    || (entry.flag == UPPER && s <= alpha)) return s;
            }
        }

        if (depth >= 4 && !ttMove) --depth;          // no remembered best move: search a ply shallower

        bool pv = beta - alpha > 1;
        if (!inCheck && !pv && std::abs(beta) < MATE_BOUND) {
            int stat = evaluate(board);
            if (depth <= 3 && stat - 120 * depth >= beta) return stat;
            if (canNull && depth >= 3 && stat >= beta && board.hasNonPawnMaterial(board.sideToMove())) {
                played[ply] = Move(Move::NO_MOVE);
                board.makeNullMove();
                int s = -search(board, depth - 3 - depth / 6, -beta, -beta + 1, ply + 1, false);
                board.unmakeNullMove();
                if (s >= beta) return beta;
            }
            if (depth >= 5) {
                int target = beta + 180;
                Movelist caps;
                movegen::legalmoves<movegen::MoveGenType::CAPTURE>(caps, board);
                for (const Move& m : caps) {
                    if (!see(board, m, target - stat)) continue;
                    played[ply] = m;
                    board.makeMove(m);
                    int s = -quiesce(board, -target, -target + 1, ply + 1);
                    if (s >= target) s = -search(board, depth - 4, -target, -target + 1, ply + 1);
                    board.unmakeMove(m);
                    if (s >= target) return s;
                }
            }
        }

        Movelist moves;
        movegen::legalmoves(moves, board);
        if (moves.empty()) return inCheck ? -MATE + ply : 0;
        bool canPrune = !pv && !inCheck && ply && depth <= 3;
        int margin = canPrune ? evaluate(board) + 100 + 120 * depth : 0;
        int quietsTried = 0;
        order(board, moves, ttMove, ply);

        int originalAlpha = alpha, best = -INF, side = board.sideToMove() == Color::WHITE ? 0 : 1;
        Move bestMove{Move::NO_MOVE};
        Move tried[constants::MAX_MOVES];
        int nTried = 0;
        for (int i = 0; i < moves.size(); ++i) {
            Move m = moves[i];
            bool quiet = !board.isCapture(m) && m.typeOf() != Move::PROMOTION;
            if (canPrune && i > 0 && best > -MATE_BOUND) {
                bool check = board.givesCheck(m) != CheckType::NO_CHECK;
                if (quiet && !check) {
                    if (quietsTried >= 3 + depth * depth) continue;      // late move pruning
                    if (margin <= alpha) continue;                       // futility pruning
                } else if (!quiet && !see(board, m, -100 * depth)) continue;
            }
            if (quiet) ++quietsTried;
            played[ply] = m;
            if (quiet) tried[nTried++] = m;
            board.makeMove(m);
            int score;
            if (i == 0) score = -search(board, depth - 1, -beta, -alpha, ply + 1);
            else {
                int r = 0;
                if (depth >= 3 && i >= 3 && quiet && !inCheck && !board.inCheck())
                    r = 1 + (i >= 8) + (depth >= 7);
                score = -search(board, depth - 1 - r, -alpha - 1, -alpha, ply + 1);
                if (score > alpha && r) score = -search(board, depth - 1, -alpha - 1, -alpha, ply + 1);
                if (score > alpha && score < beta) score = -search(board, depth - 1, -beta, -alpha, ply + 1);
            }
            board.unmakeMove(m);

            if (score > best) {
                best = score; bestMove = m;
                if (score > alpha) { alpha = score; if (ply == 0) rootMove = m; }
            }
            if (alpha >= beta) {
                if (quiet) {
                    if (m != killers[ply][0]) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                    int bonus = std::min(32 * depth * depth, 2000);
                    auto learn = [&](Move q, int b) {
                        int& h = history[side][q.from().index()][q.to().index()];
                        h += b - h * std::abs(b) / 16384;
                    };
                    learn(m, bonus);
                    for (int j = 0; j < nTried - 1; ++j)   // quiet moves searched first did not cut off
                        learn(tried[j], -bonus);
                    if (ply && played[ply - 1].move())
                        counter[played[ply - 1].from().index()][played[ply - 1].to().index()] = m;
                }
                break;
            }
        }

        int stored = best;
        if (stored > MATE_BOUND) stored += ply; else if (stored < -MATE_BOUND) stored -= ply;
        Flag flag = best <= originalAlpha ? UPPER : best >= beta ? LOWER : EXACT;
        tt->store(TTEntry{key, bestMove.move(), int16_t(stored), int8_t(std::min(depth, 127)), flag});
        return best;
    }

    // softMs: aim for this; hardMs: never exceed; clocked: stop early if little time is left
    Move think(Board board, int64_t softMs, int64_t hardMs, bool clocked, int maxDepth) {
        int tb;
        Move exact = syzygy::root(board, tb);
        if (exact != Move(Move::NO_MOVE)) {
            std::cout << "info depth 1 score cp " << tb * TB_SCORE << " pv " << uci::moveToUci(exact)
                      << " string tablebase" << std::endl;
            return exact;
        }
        std::vector<std::thread> threads;
        for (auto& h : helpers) {
            h->stop = false;
            threads.emplace_back([&h, board] { h->iterate(board, 1000000000, 1000000000, false, MAX_PLY - 1); });
        }
        Move best = iterate(board, softMs, hardMs, clocked, maxDepth);
        for (auto& h : helpers) h->stop = true;
        for (auto& t : threads) t.join();
        return best;
    }

    Move iterate(Board board, int64_t softMs, int64_t hardMs, bool clocked, int maxDepth) {
        Movelist moves;
        movegen::legalmoves(moves, board);
        if (moves.empty()) return Move(Move::NO_MOVE);
        start = Clock::now();
        hard = start + std::chrono::milliseconds(hardMs);
        nodes = 0;
        for (auto& k : killers) k[0] = k[1] = Move(Move::NO_MOVE);
        for (auto& a : history) for (auto& b : a) for (int& h : b) h /= 8;
        Move best = rootMove = moves[0];
        int score = 0;

        for (int depth = firstDepth; depth <= maxDepth; ++depth) {
            try {
                // aspiration window around the previous score
                int window = 30, alpha = -INF, beta = INF;
                if (depth >= 5) { alpha = score - window; beta = score + window; }
                while (true) {
                    int s = search(board, depth, alpha, beta, 0);
                    if (s <= alpha) alpha = std::max(-INF, alpha - window);
                    else if (s >= beta) beta = std::min<int>(INF, beta + window);
                    else { score = s; break; }
                    window *= 3;
                }
            } catch (const Timeout&) {
                if (depth > firstDepth) best = rootMove;
                break;
            }
            best = rootMove;
            if (silent) continue;
            int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
            std::cout << "info depth " << depth << " score ";
            if (std::abs(score) > MATE_BOUND) {
                int n = (MATE - std::abs(score) + 1) / 2;
                std::cout << "mate " << (score > 0 ? n : -n);
            } else std::cout << "cp " << score;
            std::cout << " nodes " << nodes << " time " << ms << " pv " << uci::moveToUci(best) << std::endl;
            if (clocked && (ms > softMs * 6 / 10 || moves.size() == 1)) break;
        }
        return best;
    }
};

// ---------- UCI ----------
bool loadNetwork(Engine& engine, const std::string& path) {
    if (!network.load(path)) return false;
    engine.resetAccumulators();
    engine.newGame();
    return true;
}

int main(int, char** argv) {
    initMasks();
    auto engine = std::make_unique<Engine>();
    // use chessbot.nnue from the engine's own folder, if there is one
    std::string self = argv[0];
    size_t slash = self.find_last_of("/\\");
    std::string dir = slash == std::string::npos ? "" : self.substr(0, slash + 1);
    bool haveNet = loadNetwork(*engine, dir + "chessbot.nnue");
    // optional book and tablebases from the same folder (get_data.py puts them there)
    bool ownBook = true;
    book::load(dir + "book.bin");
    syzygy::init(dir + "syzygy");
    Board board;
    std::thread worker;
    auto finish = [&] { if (worker.joinable()) { engine->stop = true; worker.join(); } };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "uci") std::cout << "id name Chessbot C++\nid author Aditya\n"
            "option name EvalFile type string default chessbot.nnue\n"
            "option name Threads type spin default 1 min 1 max 256\n"
            "option name OwnBook type check default true\n"
            "option name BookFile type string default book.bin\n"
            "option name SyzygyPath type string default syzygy\n"
            "info string book: " << book::entries.size() << " entries, tablebases: " << TB_LARGEST << " pieces\n"
            "info string evaluation: " << (haveNet ? "network" : "hand-written") << "\nuciok" << std::endl;
        else if (cmd == "eval") std::cout << "eval " << engine->evaluate(board) << std::endl;
        else if (cmd == "setoption") {
            finish();
            std::string word, name, value;
            in >> word >> name >> word;
            std::getline(in >> std::ws, value);
            if (name == "OwnBook") ownBook = value == "true";
            if (name == "BookFile" && !book::load(value)) std::cout << "info string could not load " << value << std::endl;
            if (name == "SyzygyPath" && !syzygy::init(value)) std::cout << "info string no tables in " << value << std::endl;
            if (name == "Threads") engine->setThreads(std::max(1, std::min(256, std::atoi(value.c_str()))));
            if (name == "EvalFile") {
                haveNet = loadNetwork(*engine, value);
                if (!haveNet) std::cout << "info string could not load " << value << std::endl;
            }
        }
        else if (cmd == "isready") std::cout << "readyok" << std::endl;
        else if (cmd == "ucinewgame") { finish(); engine->newGame(); }
        else if (cmd == "position") {
            finish();
            std::string word, fen;
            in >> word;
            if (word == "fen") {
                while (in >> word && word != "moves") fen += word + " ";
                board = Board(fen);
            } else {
                board = Board();
                in >> word;
            }
            while (in >> word) board.makeMove(uci::uciToMove(board, word));
        } else if (cmd == "go") {
            finish();
            std::string w;
            int64_t wt = -1, bt = -1, wi = 0, bi = 0, mtg = 30, movetime = -1;
            int depth = MAX_PLY - 1;
            bool unlimited = false;
            while (in >> w) {
                if (w == "wtime") in >> wt; else if (w == "btime") in >> bt;
                else if (w == "winc") in >> wi; else if (w == "binc") in >> bi;
                else if (w == "movestogo") in >> mtg; else if (w == "movetime") in >> movetime;
                else if (w == "depth") { in >> depth; unlimited = true; }
                else if (w == "infinite") unlimited = true;
            }
            int64_t soft = 2000, hard = 2000;
            bool clocked = false;
            int64_t left = board.sideToMove() == Color::WHITE ? wt : bt;
            int64_t inc = board.sideToMove() == Color::WHITE ? wi : bi;
            if (movetime >= 0) soft = hard = std::max<int64_t>(5, movetime - 30);
            else if (left >= 0) {
                int64_t avail = std::max<int64_t>(0, left - 50);
                soft = std::max<int64_t>(5, std::min(avail / std::max<int64_t>(1, mtg) + inc * 8 / 10, avail / 2));
                hard = std::max<int64_t>(5, std::min(soft * 3, avail * 6 / 10));
                clocked = true;
            } else if (unlimited) soft = hard = 1000000000;
            if (ownBook && !unlimited) {
                Move m = book::probe(board);
                if (m != Move(Move::NO_MOVE)) {
                    std::cout << "info string book move\nbestmove " << uci::moveToUci(m) << std::endl;
                    continue;
                }
            }
            engine->stop = false;
            worker = std::thread([&engine, board, soft, hard, clocked, depth] {
                Move m = engine->think(board, soft, hard, clocked, std::min(depth, MAX_PLY - 1));
                std::cout << "bestmove " << (m == Move(Move::NO_MOVE) ? "0000" : uci::moveToUci(m)) << std::endl;
            });
        } else if (cmd == "stop") finish();
        else if (cmd == "quit") break;
    }
    finish();
}
