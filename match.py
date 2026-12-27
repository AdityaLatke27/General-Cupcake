"""Play two UCI engines against each other.  python match.py --a ./chessbot --b python/chessbot_v2.py
Each opening is played twice with colours swapped."""
import argparse, os, random, sys
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine

OPENINGS = [
    "e4 e5 Nf3 Nc6", "d4 d5 c4 e6", "e4 c5 Nf3 d6", "d4 Nf6 c4 g6",
    "e4 e6 d4 d5", "e4 c6 d4 d5", "c4 e5 Nc3 Nf6", "Nf3 d5 g3 Nf6",
    "e4 e5 Bc4 Nf6", "d4 d5 Bf4 Nf6", "e4 d5 exd5 Qxd5", "d4 Nf6 c4 e6",
]

def command(path):
    return [sys.executable, path] if path.endswith(".py") else [os.path.abspath(path)]

def play(job):
    index, a, b, seconds = job
    board = chess.Board()
    for san in OPENINGS[(index // 2) % len(OPENINGS)].split():
        board.push_san(san)
    rng = random.Random(index // 2)          # same start for both colours
    for _ in range(2):
        board.push(rng.choice(list(board.legal_moves)))
    a_white = index % 2 == 0
    ea = chess.engine.SimpleEngine.popen_uci(command(a))
    eb = chess.engine.SimpleEngine.popen_uci(command(b))
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < 240:
            eng = ea if board.turn == a_white else eb
            board.push(eng.play(board, chess.engine.Limit(time=seconds), game=index).move)
    finally:
        ea.quit(); eb.quit()
    result = board.result(claim_draw=True)
    if result in ("*", "1/2-1/2"):
        return 0.5
    return 1.0 if (result == "1-0") == a_white else 0.0

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="./chessbot")
    p.add_argument("--b", default="python/chessbot_v2.py")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--time", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    jobs = [(i, args.a, args.b, args.time) for i in range(args.games)]
    with ProcessPoolExecutor(args.workers) as pool:
        scores = list(pool.map(play, jobs))
    w, d, l = scores.count(1.0), scores.count(0.5), scores.count(0.0)
    print(f"{args.a} vs {args.b}: +{w} ={d} -{l}  score {sum(scores)}/{len(scores)}")
