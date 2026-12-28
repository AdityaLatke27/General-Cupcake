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
| `nnue.hpp`, `nnue/train.py` | Neural evaluation and its trainer |
| `match.py` | Plays two engines against each other |
| `python/` | Python engines (`v2`, `v3`) and `learn.py`, which tunes v3's piece-square values |

## Results

| Change | Test | Score | Merged |
|---|---|---|---|
| Static exchange evaluation | 800 games, 0.1 s/move | 55.8% | yes |
| 250 ms clock reserve (`time-reserve` branch) | 200 games, 3+0.02 | 50.5%, no time losses either side | no |

## Neural evaluation (branch `nnue`, not yet proven)

1. In Google Colab, choose a T4 GPU, upload `nnue/train.py` and run:

       from google.colab import drive; drive.mount('/content/drive')
       !pip install chess zstandard
       !python train.py --positions 5000000 --out /content/drive/MyDrive/chessbot

2. Download `chessbot.nnue` and put it in the same folder as the compiled engine.
3. Compare against the hand-written evaluation. Build `main` in another folder, then:

       python match.py --a ./chessbot --b path/to/main/chessbot --games 400 --time 0.1

Without a `.nnue` file the engine uses the hand-written evaluation. Typing `uci` shows which one is loaded.

## Next

1. Train on real data and test
2. Endgame tablebases
3. Opening book
