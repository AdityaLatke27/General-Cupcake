# Chessbot

A UCI chess engine. The C++ engine is the competition bot; the Python engine is kept as a test baseline.

## Build (C++)

    g++ -O3 -march=native -mprefer-vector-width=512 -std=c++17 -pthread -Ifathom chessbot.cpp fathom/tbprobe.c -o chessbot

Windows (g++ from MSYS2): use `-o chessbot.exe -static`.

Add the binary to any UCI GUI, such as Cute Chess.

## Play against it

    pip install chess
    python play.py

This opens a board in your browser. Compile the engine first. Everything runs on your computer.

## Opening book and endgame tablebases (optional)

    python get_data.py        # book + 3-5 piece Syzygy tables, about 1 GB
    python get_data.py 4      # book + 3-4 piece tables only

The engine picks up `book.bin` (Polyglot format) and the `syzygy` folder from its own folder. Without them it
plays as before. UCI options: `OwnBook`, `BookFile`, `SyzygyPath`. Tablebases are probed with
[Fathom](https://github.com/jdart1/Fathom) (MIT). Check that your competition's rules allow a book and tables.

With tables loaded the engine won 70 of 70 won test endgames (KBNvK, KRPvKR, KQvKR and others, 0.05 s/move).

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

## Neural evaluation

The engine loads `chessbot.nnue` from its own folder. Keep the two together. Without the file it uses the
hand-written evaluation. Typing `uci` shows which one is loaded.

To train a new network, use `nnue/train.py` in Google Colab (T4 GPU):

    from google.colab import drive; drive.mount('/content/drive')
    !pip install chess zstandard
    !python train.py --positions 30000000 --out /content/drive/MyDrive/chessbot30m

## Results against the hand-written evaluation

| Network | Test | Score | Losses on time |
|---|---|---|---|
| 5 million positions | 400 games, 0.1 s/move | 50.5% | |
| 30 million positions | 400 games, 0.1 s/move | 63.2% | |
| 30 million positions | 80 games, 3+0.02 | 66.9% | none |

The current network has 512 neurons (30 million positions). Against the 256-neuron network above:
55.2% over 400 games at 0.1 s/move.

## Multiple cores

Set the UCI option `Threads` (in a GUI, or `setoption name Threads value 8`). The default is 1.
2 threads vs 1: 56.5% over 200 games at 0.1 s/move. Not tested with more.

## Search changes (400 games each, 0.1 s/move, one thread)

| Change | Score vs previous version | Kept |
|---|---|---|
| Late move, futility and SEE pruning | 60.0% | yes |
| History with penalties, countermoves | 54.8% | yes |
| Logarithmic late move reductions | 49.4% | no |

All kept changes vs the version before them, on a 3+0.02 clock: 62.5% over 80 games, no time losses.

Later round (400 games each):

| Change | Score vs previous version | Time per move | Kept |
|---|---|---|---|
| Internal iterative reduction | 53.4% | 0.05 s | yes |
| ProbCut | 53.9% | 0.05 s | yes |
| Capture + continuation history, "improving" (with the reduction) | 51.7%, 50.5% | 0.05, 0.15 s | no |
| Reductions by history | 47.9% | 0.05 s | no |
| Singular extensions | 43.9%, gentler form 45.4% | 0.1, 0.15 s | no |
| Quiet checks in quiescence | 47.5% | 0.1 s | no |

The two kept changes together against the version before them: 53.0% +/- 3.9% (400 games, 0.1 s/move).

Material added to the network's score (400 games each):

| Weight | Opponent | Time per move | Score |
|---|---|---|---|
| 25% | network only | 0.05 s | 64.4% |
| 50% | network only | 0.05 s | 68.5% |
| 80% | 50% | 0.05 s | 53.1% |
| 120% | 50% | 0.05 s | 47.8% |
| **80% (used)** | network only | 0.1 s | **73.4% +/- 3.8%** |

## King-based network (needs training)

The engine reads both network kinds. To train the king-based one, starting from the current weights and reusing
the positions already prepared in `<folder>`:

    python nnue/train.py --king --hidden 512 --init chessbot.nnue --positions 30000000 --out <folder>

It writes `<folder>/chessbot_king.nnue`. Rename it to `chessbot.nnue` to use it. Test it against the current
network with `match.py` before keeping it.

## Speed

`python bench.py ./chessbot` measures speed. A pure speed change must keep the node count and moves identical.

Tried and rejected: hand-written AVX2 network code (9% slower than the compiler's), and using the
transposition table in quiescence search (47.2% over 400 games).
