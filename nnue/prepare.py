"""
Prepare training positions on all CPU cores, saved in resumable pieces. No GPU needed.

    python prepare.py --positions 100000000 --out /content/drive/MyDrive/chessbot100m

Writes <out>/shard_000.npz, shard_001.npz, ... Run the same command again to continue.
Then:  python train.py --hidden 512 --positions 100000000 --out <out>
"""
import argparse, glob, json, os, time
from collections import deque
from multiprocessing import Pool
import chess, numpy as np
from train import PAD, URL, VALUE, features, lines

BATCH = 20000

def convert(batch):
    """Same filtering as train.prepare, for one batch of lines."""
    idx = np.full((len(batch), 32), PAD, np.int16)
    stm = np.zeros(len(batch), np.uint8)
    cp = np.zeros(len(batch), np.int16)
    material = np.zeros(len(batch), np.int16)
    n = 0
    for line in batch:
        d = json.loads(line)
        pv = max(d["evals"], key=lambda e: e["depth"])["pvs"][0]
        board = chess.Board(d["fen"])
        if board.is_check():
            continue
        move = pv.get("line", "").split(" ")[0]
        if move:
            victim = board.color_at(chess.parse_square(move[2:4]))
            if (victim is not None and victim != board.turn) or len(move) > 4:
                continue
        placement = d["fen"].split()[0]
        f = features(placement)
        if len(f) > 32:
            continue
        score = pv["cp"] if "cp" in pv else (3000 if pv["mate"] > 0 else -3000)
        idx[n, :len(f)] = f
        stm[n] = board.turn == chess.BLACK
        cp[n] = max(-3000, min(3000, score))
        material[n] = sum(VALUE[c.lower()] * (1 if c.isupper() else -1)
                          for c in placement if c.isalpha())
        n += 1
    return len(batch), idx[:n], stm[:n], cp[:n], material[:n]

def batches(source, skip):
    batch = []
    for i, line in enumerate(lines(source)):
        if i < skip:
            continue
        batch.append(line)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=URL)
    p.add_argument("--positions", type=int, default=100_000_000)
    p.add_argument("--out", default=".")
    p.add_argument("--shard", type=int, default=2_000_000, help="positions per file")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    saved, used, number = 0, 0, 0              # positions saved, lines read, files written
    for path in sorted(glob.glob(os.path.join(a.out, "shard_*.npz"))):
        with np.load(path) as z:
            saved += len(z["cp"])
            used = int(z["lines"])
        number += 1
    if saved >= a.positions:
        print(f"already have {saved:,} positions")
        return
    if number:
        print(f"continuing after {saved:,} positions (skipping {used:,} lines, takes a while)")

    parts, held, start, fresh = [], 0, time.time(), 0

    def write():
        nonlocal parts, held, saved, number
        idx, stm, cp, material = (np.concatenate([x[i] for x in parts]) for i in range(4))
        mask = (stm == 1) & (material != 0)     # are scores from White's view? then flip
        if mask.sum() < 100 or np.mean(np.sign(cp[mask]) == np.sign(material[mask])) > 0.5:
            cp = np.where(stm == 1, -cp, cp).astype(np.int16)
        path = os.path.join(a.out, f"shard_{number:03d}.npz")
        np.savez(path + ".tmp.npz", idx=idx, stm=stm, cp=cp, lines=used)
        os.replace(path + ".tmp.npz", path)     # never leaves a half-written shard
        saved, number, parts, held = saved + len(cp), number + 1, [], 0
        print(f"saved {saved:,} positions ({fresh / (time.time() - start):,.0f}/s)", flush=True)

    with Pool(a.workers) as pool:
        source, pending = batches(a.data, used), deque()
        while saved + held < a.positions:
            while len(pending) < a.workers * 2:  # limit what is held in memory
                batch = next(source, None)
                if batch is None:
                    break
                pending.append(pool.apply_async(convert, (batch,)))
            if not pending:
                break
            count, *arrays = pending.popleft().get()
            used += count
            parts.append(arrays)
            held += len(arrays[2])
            fresh += len(arrays[2])
            if held >= a.shard:
                write()
        if parts:
            write()
    print(f"done: {saved:,} positions in {a.out}")

if __name__ == "__main__":
    main()
