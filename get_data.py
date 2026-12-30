#!/usr/bin/env python3
"""Download the opening book and endgame tables next to the engine.

    python get_data.py        book + all 3-5 piece tables (about 1 GB)
    python get_data.py 4      book + 3-4 piece tables only (small, quick)

Safe to run again: finished files are skipped. Needs: pip install chess
"""
import os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
import chess.syzygy

HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = "https://raw.githubusercontent.com/niklasf/python-chess/master/data/polyglot/performance.bin"
TABLES = "https://tablebase.lichess.ovh/tables/standard/"


def fetch(path, *urls):
    if os.path.exists(path):
        return True
    for url in urls:
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
            return True
        except Exception as error:
            last = error
    print("failed:", os.path.basename(path), last)
    return False


def table(name_ext):
    name, ext = name_ext
    kind = "wdl" if ext == ".rtbw" else "dtz"
    return fetch(os.path.join(HERE, "syzygy", name + ext),
                 f"{TABLES}3-4-5-{kind}/{name}{ext}", f"{TABLES}3-4-5/{name}{ext}")


def main():
    pieces = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    fetch(os.path.join(HERE, "book.bin"), BOOK)
    os.makedirs(os.path.join(HERE, "syzygy"), exist_ok=True)
    names = [n for n in chess.syzygy.tablenames(piece_count=max(pieces, 5)) if len(n) - 1 <= pieces]
    files = [(n, e) for n in names for e in (".rtbw", ".rtbz")]
    done = 0
    with ThreadPoolExecutor(8) as pool:
        for ok in pool.map(table, files):
            done += ok
            print(f"\r{done}/{len(files)} table files", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
