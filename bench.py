"""Fixed-depth speed test.  python bench.py ./chessbot [depth]
Pure speed changes must keep the node count and moves identical."""
import os, sys, time
import chess, chess.engine

FENS = [chess.STARTING_FEN,
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 8",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1bn2/2pp4/3P4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 0 10",
    "2r3k1/5ppp/p3p3/1p1rP3/3P4/P4N2/1P3PPP/2R2RK1 w - - 0 22",
    "8/5pk1/6p1/8/3P4/5KP1/5P2/8 w - - 0 40"]

depth = int(sys.argv[2]) if len(sys.argv) > 2 else 15
best = None
for _ in range(3):                                   # best of 3 runs
    engine = chess.engine.SimpleEngine.popen_uci(os.path.abspath(sys.argv[1]))
    nodes, moves, start = 0, [], time.perf_counter()
    for i, fen in enumerate(FENS):
        r = engine.play(chess.Board(fen), chess.engine.Limit(depth=depth), game=i, info=chess.engine.INFO_ALL)
        nodes += r.info["nodes"]; moves.append(r.move.uci())
    t = time.perf_counter() - start
    engine.quit()
    best = t if best is None else min(best, t)
print(f"nodes {nodes}  time {best:.2f}s  nps {nodes / best:,.0f}  moves {' '.join(moves)}")
