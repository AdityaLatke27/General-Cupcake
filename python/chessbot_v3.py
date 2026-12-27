"""
CHESSBOT v3 = v2 + learned piece-square values (from weights.json, made by learn.py).
With no weights file it plays exactly like v2.   python chessbot_v3.py [weights.json]
"""
import json, os, sys
import chessbot_v2 as base

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = base.PIECES

def apply(weights):
    """weights: 768 numbers = [middlegame, endgame] x 6 pieces x 64 squares."""
    out = []
    for n, (ptype, vmg, veg, tmg, teg) in enumerate(ORIGINAL):
        a, b = n * 64, (6 + n) * 64
        out.append((ptype, vmg, veg,
                    [tmg[i] + round(weights[a + i]) for i in range(64)],
                    [teg[i] + round(weights[b + i]) for i in range(64)]))
    base.PIECES = tuple(out)

def load(path):
    if os.path.exists(path):
        with open(path) as f:
            apply(json.load(f))

if __name__ == "__main__":
    load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "weights.json"))
    base.main()
