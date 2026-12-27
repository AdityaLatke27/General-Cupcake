"""
CHESSBOT v2 - UCI chess engine. Needs only python-chess.

Run directly, or add to a chess GUI (Cute Chess, Arena...) as a UCI engine.
"""
from __future__ import annotations

import sys
import threading
import time

import chess

MATE = 100_000
MATE_BOUND = MATE - 1_000      # scores beyond this are "mate in N"
INF = 1_000_000
MAX_PLY = 100
EXACT, LOWER, UPPER = 0, 1, 2

# ---------- EVALUATION TABLES ----------
# Written from White's side, rank 8 first (as you would see a board).
# Based on the "Simplified Evaluation Function" tables.

def _table(text):
    v = [int(x) for x in text.split()]
    assert len(v) == 64
    # flip so that index 0 = a1 for White
    return [v[sq ^ 56] for sq in range(64)]

PAWN_MG = _table("""
  0   0   0   0   0   0   0   0
 50  50  50  50  50  50  50  50
 10  10  20  30  30  20  10  10
  5   5  10  25  25  10   5   5
  0   0   0  20  20   0   0   0
  5  -5 -10   0   0 -10  -5   5
  5  10  10 -20 -20  10  10   5
  0   0   0   0   0   0   0   0""")
PAWN_EG = _table("""
  0   0   0   0   0   0   0   0
 90  90  90  90  90  90  90  90
 60  60  60  60  60  60  60  60
 35  35  35  35  35  35  35  35
 20  20  20  20  20  20  20  20
 10  10  10  10  10  10  10  10
  0   0   0   0   0   0   0   0
  0   0   0   0   0   0   0   0""")
KNIGHT = _table("""
-50 -40 -30 -30 -30 -30 -40 -50
-40 -20   0   0   0   0 -20 -40
-30   0  10  15  15  10   0 -30
-30   5  15  20  20  15   5 -30
-30   0  15  20  20  15   0 -30
-30   5  10  15  15  10   5 -30
-40 -20   0   5   5   0 -20 -40
-50 -40 -30 -30 -30 -30 -40 -50""")
BISHOP = _table("""
-20 -10 -10 -10 -10 -10 -10 -20
-10   0   0   0   0   0   0 -10
-10   0   5  10  10   5   0 -10
-10   5   5  10  10   5   5 -10
-10   0  10  10  10  10   0 -10
-10  10  10  10  10  10  10 -10
-10   5   0   0   0   0   5 -10
-20 -10 -10 -10 -10 -10 -10 -20""")
ROOK = _table("""
  0   0   0   0   0   0   0   0
  5  10  10  10  10  10  10   5
 -5   0   0   0   0   0   0  -5
 -5   0   0   0   0   0   0  -5
 -5   0   0   0   0   0   0  -5
 -5   0   0   0   0   0   0  -5
 -5   0   0   0   0   0   0  -5
  0   0   0   5   5   0   0   0""")
QUEEN = _table("""
-20 -10 -10  -5  -5 -10 -10 -20
-10   0   0   0   0   0   0 -10
-10   0   5   5   5   5   0 -10
 -5   0   5   5   5   5   0  -5
  0   0   5   5   5   5   0  -5
-10   5   5   5   5   5   0 -10
-10   0   5   0   0   0   0 -10
-20 -10 -10  -5  -5 -10 -10 -20""")
KING_MG = _table("""
-30 -40 -40 -50 -50 -40 -40 -30
-30 -40 -40 -50 -50 -40 -40 -30
-30 -40 -40 -50 -50 -40 -40 -30
-30 -40 -40 -50 -50 -40 -40 -30
-20 -30 -30 -40 -40 -30 -30 -20
-10 -20 -20 -20 -20 -20 -20 -10
 20  20   0   0   0   0  20  20
 20  30  10   0   0  10  30  20""")
KING_EG = _table("""
-50 -40 -30 -20 -20 -30 -40 -50
-30 -20 -10   0   0 -10 -20 -30
-30 -10  20  30  30  20 -10 -30
-30 -10  30  40  40  30 -10 -30
-30 -10  30  40  40  30 -10 -30
-30 -10  20  30  30  20 -10 -30
-30 -30   0   0   0   0 -30 -30
-50 -30 -30 -30 -30 -30 -30 -50""")

# (piece type, mg value, eg value, mg table, eg table)
PIECES = (
    (chess.PAWN, 100, 120, PAWN_MG, PAWN_EG),
    (chess.KNIGHT, 320, 300, KNIGHT, KNIGHT),
    (chess.BISHOP, 335, 320, BISHOP, BISHOP),
    (chess.ROOK, 500, 530, ROOK, ROOK),
    (chess.QUEEN, 900, 950, QUEEN, QUEEN),
    (chess.KING, 0, 0, KING_MG, KING_EG),
)
VALUE = {None: 0, 1: 100, 2: 320, 3: 335, 4: 500, 5: 900, 6: 0}
PHASE = {2: 1, 3: 1, 4: 2, 5: 4}            # 24 = all pieces on board
PASSED_BONUS = (0, 5, 10, 20, 35, 60, 100, 0)

# Masks: squares an enemy pawn must occupy to stop a pawn being "passed".
PASSED_MASK = [[0] * 64, [0] * 64]
for _sq in range(64):
    _f, _r = _sq & 7, _sq >> 3
    for _nf in range(max(0, _f - 1), min(7, _f + 1) + 1):
        for _nr in range(8):
            if _nr > _r:
                PASSED_MASK[chess.WHITE][_sq] |= 1 << (_nr * 8 + _nf)
            if _nr < _r:
                PASSED_MASK[chess.BLACK][_sq] |= 1 << (_nr * 8 + _nf)


def evaluate(board: chess.Board) -> int:
    """Score in centipawns from the side to move's point of view."""
    mg = eg = phase = 0
    material = [0, 0]
    pawns = board.pawns

    for color in (chess.WHITE, chess.BLACK):
        own = board.occupied_co[color]
        sign = 1 if color else -1
        flip = 0 if color else 56
        for ptype, vmg, veg, tmg, teg in PIECES:
            bb = board.pieces_mask(ptype, color)
            while bb:
                low = bb & -bb
                sq = low.bit_length() - 1
                bb ^= low
                i = sq ^ flip
                mg += sign * (vmg + tmg[i])
                eg += sign * (veg + teg[i])
                material[color] += VALUE[ptype]
                phase += PHASE.get(ptype, 0)

                if ptype == chess.PAWN:
                    if not PASSED_MASK[color][sq] & pawns & board.occupied_co[not color]:
                        r = sq >> 3 if color else 7 - (sq >> 3)
                        mg += sign * PASSED_BONUS[r] // 2
                        eg += sign * PASSED_BONUS[r]
                    if chess.BB_FILES[sq & 7] & pawns & own & ~low:   # doubled
                        mg -= sign * 8
                        eg -= sign * 12
                elif ptype == chess.ROOK:
                    f = chess.BB_FILES[sq & 7]
                    if not f & pawns & own:
                        mg += sign * (15 if f & pawns else 25)
                elif ptype == chess.KING:
                    # pawn shield in front of the king (middlegame only)
                    zone = chess.BB_KING_ATTACKS[sq] & pawns & own
                    mg += sign * 10 * min(3, chess.popcount(zone))

        if chess.popcount(board.bishops & own) >= 2:
            mg += sign * 30
            eg += sign * 45

    phase = min(phase, 24)
    score = (mg * phase + eg * (24 - phase)) // 24

    # Mop-up: when clearly winning an endgame, drive the losing king to the
    # edge and bring our king closer, so that the win gets converted.
    diff = material[chess.WHITE] - material[chess.BLACK]
    if phase <= 10 and abs(diff) >= 300:
        winner = diff > 0
        wk, lk = board.king(winner), board.king(not winner)
        lf, lr = lk & 7, lk >> 3
        edge = max(3 - lf, lf - 4) + max(3 - lr, lr - 4)
        bonus = 12 * edge + 6 * (14 - chess.square_manhattan_distance(wk, lk))
        score += bonus if winner else -bonus

    return score if board.turn else -score


class Timeout(Exception):
    pass


class Engine:
    def __init__(self):
        self.stop = threading.Event()
        self.new_game()

    def new_game(self):
        self.tt = {}
        self.history = {}
        self.killers = [[None, None] for _ in range(MAX_PLY + 1)]

    # ---------- helpers ----------
    def _tick(self):
        self.nodes += 1
        if self.nodes & 255 == 0:
            if self.stop.is_set() or time.perf_counter() >= self.hard:
                raise Timeout

    def _order(self, board, moves, tt_move, ply):
        k1, k2 = self.killers[ply]
        hist = self.history
        turn = board.turn

        def key(m):
            if m == tt_move:
                return 10_000_000
            victim = board.piece_type_at(m.to_square)
            if victim is None and board.is_en_passant(m):
                victim = chess.PAWN
            if victim:
                return 1_000_000 + 10 * VALUE[victim] - VALUE[board.piece_type_at(m.from_square)]
            if m.promotion:
                return 900_000 + VALUE[m.promotion]
            if m == k1:
                return 800_000
            if m == k2:
                return 790_000
            return hist.get((turn, m.from_square, m.to_square), 0)

        moves.sort(key=key, reverse=True)
        return moves

    # ---------- quiescence ----------
    def quiesce(self, board, alpha, beta, ply):
        self._tick()
        in_check = board.is_check()
        if ply >= MAX_PLY:
            return evaluate(board)

        if in_check:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
            best = -INF
            stand = None
        else:
            stand = evaluate(board)
            if stand >= beta:
                return stand
            alpha = max(alpha, stand)
            best = stand
            moves = list(board.generate_legal_captures())

        for m in self._order(board, moves, None, ply):
            if stand is not None and not m.promotion:
                victim = board.piece_type_at(m.to_square) or chess.PAWN
                if stand + VALUE[victim] + 200 <= alpha:     # delta pruning
                    continue
            board.push(m)
            score = -self.quiesce(board, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best

    # ---------- main search ----------
    def search(self, board, depth, alpha, beta, ply, can_null=True):
        self._tick()

        if ply:
            # A single repetition is treated as a draw inside the search.
            if (board.halfmove_clock >= 4 and board.is_repetition(2)) \
                    or board.is_insufficient_material():
                return 0
            if board.halfmove_clock >= 100:
                return -MATE + ply if board.is_checkmate() else 0

        in_check = board.is_check()
        if in_check and ply < MAX_PLY // 2:
            depth += 1                                   # check extension
        if depth <= 0 or ply >= MAX_PLY:
            return self.quiesce(board, alpha, beta, ply)

        key = board._transposition_key()
        entry = self.tt.get(key)
        tt_move = None
        if entry:
            d, score, flag, tt_move = entry
            if ply and d >= depth:
                if score > MATE_BOUND:
                    score -= ply
                elif score < -MATE_BOUND:
                    score += ply
                if flag == EXACT or (flag == LOWER and score >= beta) \
                        or (flag == UPPER and score <= alpha):
                    return score

        pv_node = beta - alpha > 1
        if not in_check and not pv_node and abs(beta) < MATE_BOUND:
            static = evaluate(board)
            # Far above beta near the leaves: trust it.
            if depth <= 3 and static - 120 * depth >= beta:
                return static
            # Null move: if passing still beats beta, cut off.
            if can_null and depth >= 3 and static >= beta \
                    and board.occupied_co[board.turn] & ~(board.pawns | board.kings):
                board.push(chess.Move.null())
                score = -self.search(board, depth - 3 - depth // 6, -beta,
                                     -beta + 1, ply + 1, False)
                board.pop()
                if score >= beta:
                    return beta

        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0

        original_alpha = alpha
        best, best_move = -INF, None

        for i, m in enumerate(self._order(board, moves, tt_move, ply)):
            quiet = not m.promotion and not board.is_capture(m)
            board.push(m)
            if i == 0:
                score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                # Late move reduction + principal variation search.
                r = 0
                if depth >= 3 and i >= 3 and quiet and not in_check and not board.is_check():
                    r = 1 + (i >= 8) + (depth >= 7)
                score = -self.search(board, depth - 1 - r, -alpha - 1, -alpha, ply + 1)
                if score > alpha and r:
                    score = -self.search(board, depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()

            if score > best:
                best, best_move = score, m
                if score > alpha:
                    alpha = score
                    if ply == 0:
                        self.root_move = m
            if alpha >= beta:
                if quiet:
                    k = self.killers[ply]
                    if m != k[0]:
                        k[0], k[1] = m, k[0]
                    h = (board.turn, m.from_square, m.to_square)
                    self.history[h] = min(self.history.get(h, 0) + depth * depth, 700_000)
                break

        flag = UPPER if best <= original_alpha else LOWER if best >= beta else EXACT
        stored = best
        if stored > MATE_BOUND:
            stored += ply
        elif stored < -MATE_BOUND:
            stored -= ply
        if len(self.tt) > 600_000:
            self.tt.clear()
        self.tt[key] = (depth, stored, flag, best_move)
        return best

    # ---------- iterative deepening ----------
    def think(self, board, soft=2.0, hard=None, max_depth=64, out=None):
        board = board.copy()          # a timeout can leave moves pushed
        root = board.copy()
        moves = list(board.legal_moves)
        if not moves:
            return None
        start = time.perf_counter()
        self.hard = start + (hard if hard is not None else soft)
        self.nodes = 0
        self.killers = [[None, None] for _ in range(MAX_PLY + 1)]
        self.history = {k: v // 8 for k, v in self.history.items()}
        best = self.root_move = moves[0]

        for depth in range(1, max_depth + 1):
            try:
                score = self.search(board, depth, -INF, INF, 0)
            except Timeout:
                # Moves that already beat the previous best are safe to use.
                if depth > 1:
                    best = self.root_move
                board = root
                break
            best = self.root_move
            elapsed = time.perf_counter() - start
            if out:
                if abs(score) > MATE_BOUND:
                    n = (MATE - abs(score) + 1) // 2
                    text = f"mate {n if score > 0 else -n}"
                else:
                    text = f"cp {score}"
                out(f"info depth {depth} score {text} nodes {self.nodes} "
                    f"time {int(elapsed * 1000)} pv {best.uci()}")
            if elapsed > soft * 0.6 and hard is not None:
                break
            if len(moves) == 1 and hard is not None:
                break
        return best


# ---------- UCI ----------
def parse_position(words):
    if words[0] == "startpos":
        board, rest = chess.Board(), words[1:]
    else:
        board, rest = chess.Board(" ".join(words[1:7])), words[7:]
    if rest and rest[0] == "moves":
        for uci in rest[1:]:
            board.push_uci(uci)
    return board


def time_budget(args, turn):
    """Return (soft, hard, max_depth) in seconds from a UCI 'go' command."""
    def get(name):
        return int(args[args.index(name) + 1]) if name in args else None

    depth = get("depth") or 64
    movetime = get("movetime")
    if movetime is not None:
        t = max(0.01, movetime / 1000 - 0.05)
        return t, None, depth
    left = get("wtime" if turn else "btime")
    if left is None:
        return (10**9 if "infinite" in args or "depth" in args else 2.0), None, depth
    inc = get("winc" if turn else "binc") or 0
    mtg = get("movestogo") or 30
    left_s = max(0.0, left / 1000 - 0.1)
    soft = min(left_s / mtg + inc / 1000 * 0.8, left_s * 0.5)
    hard = min(soft * 3, left_s * 0.6)
    return max(0.01, soft), max(0.01, hard), depth


def main():
    engine = Engine()
    board = chess.Board()
    worker = None

    def say(s):
        print(s, flush=True)

    def finish():
        if worker:
            engine.stop.set()
            worker.join()

    def go(pos, soft, hard, depth):
        move = engine.think(pos, soft, hard, depth, out=say)
        say(f"bestmove {move.uci() if move else '0000'}")

    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        cmd = words[0]
        if cmd == "uci":
            say("id name Chessbot v2")
            say("id author Aditya")
            say("uciok")
        elif cmd == "isready":
            say("readyok")
        elif cmd == "ucinewgame":
            finish()
            engine.new_game()
        elif cmd == "position":
            finish()
            board = parse_position(words[1:])
        elif cmd == "go":
            finish()
            engine.stop.clear()
            worker = threading.Thread(
                target=go, args=(board.copy(), *time_budget(words, board.turn)))
            worker.start()
        elif cmd == "stop":
            finish()
        elif cmd == "quit":
            break
    finish()


if __name__ == "__main__":
    main()
