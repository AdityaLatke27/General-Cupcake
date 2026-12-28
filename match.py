"""Play two UCI engines against each other.  python match.py --a ./chessbot --b python/chessbot_v2.py
Each opening is played twice with colours swapped."""
import argparse, math, os, random, sys, time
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
    index, a, b, seconds, clock, threads = job
    board = chess.Board()
    for san in OPENINGS[(index // 2) % len(OPENINGS)].split():
        board.push_san(san)
    rng = random.Random(index // 2)          # same start for both colours
    for _ in range(2):
        board.push(rng.choice(list(board.legal_moves)))
    a_white = index % 2 == 0
    ea = chess.engine.SimpleEngine.popen_uci(command(a))
    eb = chess.engine.SimpleEngine.popen_uci(command(b))
    for engine, n in ((ea, threads[0]), (eb, threads[1])):
        if n > 1:
            engine.configure({"Threads": n})
    left = {True: clock[0], False: clock[0]} if clock else None
    flagged = None
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < 240:
            eng = ea if board.turn == a_white else eb
            if clock:
                limit = chess.engine.Limit(white_clock=left[True], black_clock=left[False],
                                           white_inc=clock[1], black_inc=clock[1])
            else:
                limit = chess.engine.Limit(time=seconds)
            start = time.perf_counter()
            move = eng.play(board, limit, game=index).move
            if clock:
                left[board.turn] -= time.perf_counter() - start
                if left[board.turn] < 0:
                    flagged = board.turn
                    break
                left[board.turn] += clock[1]
            board.push(move)
    finally:
        ea.quit(); eb.quit()
    if flagged is not None:                       # ran out of time: loses
        a_lost = flagged == a_white
        return (0.0 if a_lost else 1.0), ("a" if a_lost else "b")
    result = board.result(claim_draw=True)
    if result in ("*", "1/2-1/2"):
        return 0.5, None
    return (1.0 if (result == "1-0") == a_white else 0.0), None

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="./chessbot")
    p.add_argument("--b", default="python/chessbot_v2.py")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--time", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--clock", help="play on a clock instead, as base+increment seconds, e.g. 5+0.05")
    p.add_argument("--threads-a", type=int, default=1)
    p.add_argument("--threads-b", type=int, default=1)
    args = p.parse_args()
    clock = tuple(float(x) for x in args.clock.split("+")) if args.clock else None
    jobs = [(i, args.a, args.b, args.time, clock, (args.threads_a, args.threads_b)) for i in range(args.games)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(play, jobs))
    scores = [r[0] for r in results]
    w, d, l = scores.count(1.0), scores.count(0.5), scores.count(0.0)
    print(f"{args.a} vs {args.b}: +{w} ={d} -{l}  score {sum(scores)}/{len(scores)}")
    n, mean = len(scores), sum(scores) / len(scores)
    margin = 1.96 * math.sqrt(sum((x - mean) ** 2 for x in scores) / n / n)
    print(f"score {mean:.1%} +/- {margin:.1%} (95% confidence)")
    if clock:
        flags = [r[1] for r in results]
        print(f"losses on time: a={flags.count('a')} b={flags.count('b')}")
