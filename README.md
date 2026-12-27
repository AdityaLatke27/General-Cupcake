# Chessbot

A UCI chess engine. The C++ engine is the competition bot; the Python engine is kept as a test baseline.

## Build (C++)

    g++ -O3 -march=native -std=c++17 -pthread chessbot.cpp -o chessbot

Windows (g++ from MSYS2): use `-o chessbot.exe -static`.

Add the binary to any UCI GUI, such as Cute Chess.

## Test

    pip install chess
    python match.py --a ./chessbot --b python/chessbot_v2.py --games 40 --time 0.3

To test a change, build the old and new versions under different names and pass both to `match.py`.
Keep the change only if it wins.

First result: C++ vs Python v2, 39 wins, 1 draw, 0 losses (40 games, 0.3 s per move, Linux).

## Layout

| Path | Contents |
|---|---|
| `chessbot.cpp` | C++ engine |
| `chess.hpp` | Move generation: [Disservin/chess-library](https://github.com/Disservin/chess-library) (licence in `chess-library-LICENSE`) |
| `match.py` | Plays two engines against each other |
| `python/` | Python engines (`v2`, `v3`) and `learn.py`, which tunes v3's piece-square values |

## Next

1. Bigger time reserve for fast games
2. Static exchange evaluation and better history-based move ordering
3. Neural network evaluation (NNUE style)
