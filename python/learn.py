"""
Self-learning loop:  play games -> learn from ALL saved games -> test -> keep if better.

    python learn.py --rounds 5 --games 1000 --workers 4

Needs: pip install chess numpy   (chessbot_v2.py and chessbot_v3.py in the same folder)
Games are saved in ./games. Drop PGNs of online games in there too.
"""
import argparse, glob, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, chess.pgn
import numpy as np
import chessbot_v2 as base

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "chessbot_v3.py")
GAMES = os.path.join(HERE, "games")
BEST = os.path.join(HERE, "weights.json")
CAND = os.path.join(HERE, "candidate.json")

def play(job):
    seed, white, black, seconds = job
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(6):                       # random start, so games differ
        if not board.is_game_over():
            board.push(rng.choice(list(board.legal_moves)))
    w = chess.engine.SimpleEngine.popen_uci([sys.executable, ENGINE, white])
    b = chess.engine.SimpleEngine.popen_uci([sys.executable, ENGINE, black])
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < 300:
            e = w if board.turn else b
            board.push(e.play(board, chess.engine.Limit(time=seconds)).move)
    finally:
        w.quit(); b.quit()
    game = chess.pgn.Game.from_board(board)
    result = board.result(claim_draw=True)
    game.headers["Result"] = "1/2-1/2" if result == "*" else result
    return str(game)

def save(pgns, name):
    os.makedirs(GAMES, exist_ok=True)
    with open(os.path.join(GAMES, name), "w") as f:
        f.write("\n\n".join(pgns) + "\n")

def positions():
    """Quiet positions from every saved game, with the final result."""
    for path in glob.glob(os.path.join(GAMES, "*.pgn")):
        with open(path, errors="ignore") as f:
            while (game := chess.pgn.read_game(f)) is not None:
                y = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(game.headers.get("Result"))
                if y is None or game.headers.get("Variant", "Standard") != "Standard":
                    continue
                board = game.board()
                for n, move in enumerate(game.mainline_moves()):
                    if n >= 10 and n % 3 == 0 and not board.is_check() \
                            and not board.is_capture(move) and not move.promotion:
                        yield board, y
                    board.push(move)

def learn():
    rows, cols, vals, offset, ys = [], [], [], [], []
    for k, (board, y) in enumerate(positions()):
        pieces = board.piece_map()
        phase = min(24, sum(base.PHASE.get(p.piece_type, 0) for p in pieces.values()))
        for sq, p in pieces.items():
            i = (p.piece_type - 1) * 64 + (sq if p.color else sq ^ 56)
            sign = 1 if p.color else -1
            rows += [k, k]
            cols += [i, 384 + i]
            vals += [sign * phase / 24, sign * (1 - phase / 24)]
        e = base.evaluate(board)              # v2's own opinion, White's view
        offset.append(e if board.turn else -e)
        ys.append(y)
    n = len(ys)
    if n == 0:
        raise SystemExit("No positions found.")
    rows, cols, vals = np.array(rows), np.array(cols), np.array(vals)
    offset, ys = np.array(offset, float), np.array(ys)
    K = np.log(10) / 400
    w = np.zeros(768); m = np.zeros(768); v = np.zeros(768)
    for step in range(1, 601):                # Adam gradient descent
        score = offset + np.bincount(rows, vals * w[cols], minlength=n)
        pred = 1 / (1 + np.exp(-K * np.clip(score, -3000, 3000)))
        err = (pred - ys) * pred * (1 - pred)
        grad = 2 * K * np.bincount(cols, vals * err[rows], minlength=768) / n
        grad += 8e-4 * w / n                  # stay close to v2 until there is lots of data
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        w -= 1.0 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-9)
    print(f"learned from {n} positions; biggest change {np.abs(w).max():.0f} centipawns")
    with open(CAND, "w") as f:
        json.dump(w.tolist(), f)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--games", type=int, default=1000, help="self-play games per round")
    p.add_argument("--test", type=int, default=400, help="test games per round")
    p.add_argument("--time", type=float, default=0.1, help="seconds per move")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()
    for r in range(a.rounds):
        seed = int(time.time())
        with ProcessPoolExecutor(a.workers) as pool:
            jobs = [(seed + i, BEST, BEST, a.time) for i in range(a.games)]
            save(list(pool.map(play, jobs)), f"self_{seed}.pgn")
            learn()
            # pairs share a start position, with colours swapped
            jobs = [(seed + 10**7 + i // 2, *((CAND, BEST) if i % 2 == 0 else (BEST, CAND)), a.time)
                    for i in range(a.test)]
            pgns = list(pool.map(play, jobs))
        save(pgns, f"test_{seed}.pgn")
        points = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}
        score = 0
        for i, g in enumerate(pgns):
            s = points[g.split('[Result "')[1].split('"')[0]]
            score += s if i % 2 == 0 else 1 - s
        score /= len(pgns)
        better = score >= 0.54
        if better:
            os.replace(CAND, BEST)
        print(f"round {r + 1}: new weights scored {score:.0%} -> {'KEPT' if better else 'rejected'}")
