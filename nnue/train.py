"""
Train the evaluation network on Lichess's Stockfish-labelled positions.

Colab (Runtime -> Change runtime type -> T4 GPU):
    !pip install chess zstandard
    !python train.py --positions 30000000 --out /content/drive/MyDrive/chessbot

Bigger network: add --hidden 512. Each size has its own output file and checkpoint:
256 gives chessbot.nnue, 512 gives chessbot512.nnue. Rename it to chessbot.nnue next to the engine.
Running the same command again resumes from the last finished epoch.
King-based network (writes chessbot_king.nnue), starting from your current one:
    !python train.py --king --hidden 512 --init chessbot.nnue --positions 30000000 --out <same folder>
Prepared positions are cached in <out>, so a restart skips the download.
"""
import argparse, glob, io, json, os, struct, time
import chess, numpy as np, torch, zstandard

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
HIDDEN, PAD, SCALE, QA, QB = 256, 768, 400, 255, 64
BUCKETS = 4                                    # king areas, as in nnue.hpp
PIECE = {c: (0 if c.isupper() else 384) + "pnbrqk".index(c.lower()) * 64 for c in "PNBRQKpnbrqk"}
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}

def lines(source):
    if source.startswith("http"):
        import urllib.request
        raw = urllib.request.urlopen(source, timeout=60)
    else:
        raw = open(source, "rb")
    reader = zstandard.ZstdDecompressor().stream_reader(raw)
    yield from io.TextIOWrapper(reader, encoding="utf-8")

def features(placement):
    """Feature numbers from White's point of view (a1 = square 0)."""
    out, rank, file = [], 7, 0
    for ch in placement:
        if ch == "/":
            rank, file = rank - 1, 0
        elif ch.isdigit():
            file += int(ch)
        else:
            out.append(PIECE[ch] + rank * 8 + file)
            file += 1
    return out

def prepare(source, limit):
    idx = np.full((limit, 32), PAD, np.int16)
    stm = np.zeros(limit, np.uint8)            # 1 = black to move
    cp = np.zeros(limit, np.int16)
    material = np.zeros(limit, np.int16)       # white minus black, for a sanity check
    n, start = 0, time.time()
    for line in lines(source):
        if n >= limit:
            break
        d = json.loads(line)
        pv = max(d["evals"], key=lambda e: e["depth"])["pvs"][0]
        board = chess.Board(d["fen"])
        if board.is_check():
            continue
        move = pv.get("line", "").split(" ")[0]
        if move:                                # skip positions with a capture pending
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
        if n % 500000 == 0:
            print(f"prepared {n:,} positions ({n / (time.time() - start):,.0f}/s)", flush=True)
    idx, stm, cp, material = idx[:n], stm[:n], cp[:n], material[:n]

    # Are scores from White's side or the mover's side? Check with Black to move.
    mask = (stm == 1) & (material != 0)
    if mask.sum() > 100:
        agree = np.mean(np.sign(cp[mask]) == np.sign(material[mask]))
        white_pov = agree > 0.5
        print(f"scores are from {'White' if white_pov else 'the side to move'}'s view "
              f"(sign matches White's material {agree:.0%} of the time)")
    else:
        white_pov = True
    if white_pov:
        cp = np.where(stm == 1, -cp, cp).astype(np.int16)
    return idx, stm, cp                         # cp is now from the mover's view

def load_shards(folder, limit):
    """Positions made by prepare.py (scores already from the mover's view)."""
    paths = sorted(p for p in glob.glob(os.path.join(folder, "shard_*.npz")) if ".tmp" not in p)
    if not paths:
        return None
    sizes = []
    for path in paths:
        with np.load(path) as z:
            sizes.append(len(z["cp"]))
    total = min(sum(sizes), limit)
    idx = np.empty((total, 32), np.int16)
    stm, cp = np.empty(total, np.uint8), np.empty(total, np.int16)
    at = 0
    for path in paths:
        if at >= total:
            break
        with np.load(path) as z:
            n = min(len(z["cp"]), total - at)
            idx[at:at + n], stm[at:at + n], cp[at:at + n] = z["idx"][:n], z["stm"][:n], z["cp"][:n]
        at += n
    print(f"loaded {total:,} positions from {len(paths)} shards")
    return idx, stm, cp

class Net(torch.nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.ft = torch.nn.EmbeddingBag(769, hidden, mode="sum", padding_idx=PAD)
        torch.nn.init.uniform_(self.ft.weight, -0.05, 0.05)
        with torch.no_grad():
            self.ft.weight[PAD].zero_()
        self.bias = torch.nn.Parameter(torch.zeros(hidden))
        self.out = torch.nn.Linear(2 * hidden, 1)

    def forward(self, us, them):
        a = torch.clamp(self.ft(us) + self.bias, 0, 1)
        b = torch.clamp(self.ft(them) + self.bias, 0, 1)
        return self.out(torch.cat([a, b], 1)).squeeze(1)

def king_indices(f):
    """(index into the per-king-area weights, mirrored feature) for one side's features."""
    own_king = (f >= 320) & (f < 384)
    king = ((f - 320) * own_king).sum(1)
    mirrored = (king % 8) >= 4
    king = torch.where(mirrored, king ^ 7, king)
    rank = king // 8
    bucket = torch.where(rank == 0, (king % 8 >= 2).long(), torch.where(rank == 1, 2, 3))
    g = torch.where(mirrored[:, None] & (f != PAD), f ^ 7, f)
    return torch.where(f == PAD, BUCKETS * 768, bucket[:, None] * 768 + g), g

class KingNet(torch.nn.Module):
    """Input weights = a shared part (learns from every position) + a part for the king's area."""
    def __init__(self, hidden):
        super().__init__()
        self.ft = torch.nn.EmbeddingBag(769, hidden, mode="sum", padding_idx=PAD)
        self.area = torch.nn.EmbeddingBag(BUCKETS * 768 + 1, hidden, mode="sum", padding_idx=BUCKETS * 768)
        torch.nn.init.uniform_(self.ft.weight, -0.05, 0.05)
        with torch.no_grad():
            self.ft.weight[PAD].zero_()
            self.area.weight.zero_()
        self.bias = torch.nn.Parameter(torch.zeros(hidden))
        self.out = torch.nn.Linear(2 * hidden, 1)

    def side(self, f):
        area, shared = king_indices(f)
        return torch.clamp(self.ft(shared) + self.area(area) + self.bias, 0, 1)

    def forward(self, us, them):
        return self.out(torch.cat([self.side(us), self.side(them)], 1)).squeeze(1)

    def limit(self):                            # keeps the integer version from overflowing
        for t in (self.ft.weight, self.area.weight, self.bias, self.out.weight):
            t.clamp_(-1.2, 1.2) if t is not self.out.weight else t.clamp_(-1.98, 1.98)

def load_weights(net, path):
    """Start from an existing CBN1 network of the same width instead of from random numbers."""
    with open(path, "rb") as f:
        assert f.read(4) == b"CBN1", "--init needs a normal (not king-based) .nnue file"
        h = struct.unpack("<i", f.read(4))[0]
        assert h == net.bias.numel(), f"{path} has width {h}; use --hidden {h}"
        def read(n, scale, kind="<i2"):
            return torch.from_numpy(np.frombuffer(f.read(n * int(kind[-1])), kind).astype(np.float32) / scale)
        with torch.no_grad():
            net.ft.weight[:768] = read(768 * h, QA).view(768, h)
            net.bias[:] = read(h, QA)
            net.out.weight[0] = read(2 * h, QB)
            net.out.bias[:] = read(1, QA * QB, "<i4")

def export(net, path):
    def q(t, scale, kind):
        return np.round(t.detach().cpu().numpy() * scale).astype(kind).tobytes()
    with open(path, "wb") as f:
        if isinstance(net, KingNet):
            f.write(b"CBN2" + struct.pack("<ii", net.bias.numel(), BUCKETS))
            areas = net.area.weight[:BUCKETS * 768].view(BUCKETS, 768, -1)
            f.write(q(areas + net.ft.weight[:768], QA, "<i2"))
        else:
            f.write(b"CBN1" + struct.pack("<i", net.bias.numel()))
            f.write(q(net.ft.weight[:768], QA, "<i2"))
        f.write(q(net.bias, QA, "<i2"))
        f.write(q(net.out.weight[0], QB, "<i2"))
        f.write(q(net.out.bias, QA * QB, "<i4"))

def perspectives(w, black_to_move):
    """(side to move's features, opponent's features)"""
    b = torch.where(w == PAD, w, ((w + 384) % 768) ^ 56)
    flip = black_to_move[:, None]
    return torch.where(flip, b, w), torch.where(flip, w, b)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=URL, help="URL or local .jsonl.zst file")
    p.add_argument("--positions", type=int, default=30_000_000)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--out", default=".")
    p.add_argument("--hidden", type=int, default=HIDDEN, help="network width: 256, 512...")
    p.add_argument("--king", action="store_true", help="king-based network")
    p.add_argument("--init", help="start from this .nnue file")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, f"positions_{a.positions}.npz")
    shards = load_shards(a.out, a.positions)
    if shards:
        idx, stm, cp = shards
    elif os.path.exists(cache):
        z = np.load(cache)
        idx, stm, cp = z["idx"], z["stm"], z["cp"]
        print(f"loaded {len(cp):,} cached positions (delete {cache} to rebuild)")
    else:
        idx, stm, cp = prepare(a.data, a.positions)
        np.savez(cache, idx=idx, stm=stm, cp=cp)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("training on", device, f"with {len(cp):,} positions")
    idx_t, stm_t, cp_t = torch.from_numpy(idx), torch.from_numpy(stm), torch.from_numpy(cp)
    n_val = max(1, len(cp) // 50)
    n_train = len(cp) - n_val
    net = (KingNet if a.king else Net)(a.hidden).to(device)
    if a.init:
        load_weights(net, a.init)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, a.epochs // 3), gamma=0.3)

    tag = "_king" if a.king else "" if a.hidden == HIDDEN else str(a.hidden)
    checkpoint = os.path.join(a.out, f"checkpoint{tag}.pt")
    done = 0
    if os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location=device)
        if saved["positions"] == len(cp) and saved["epochs"] == a.epochs:
            net.load_state_dict(saved["net"])
            opt.load_state_dict(saved["opt"])
            sched.load_state_dict(saved["sched"])
            done = saved["done"]
            print(f"resuming after epoch {done}")

    def loss_on(sel):
        w = idx_t[sel].to(device).long()
        us, them = perspectives(w, stm_t[sel].to(device).bool())
        target = torch.sigmoid(cp_t[sel].to(device).float() / SCALE)
        return ((torch.sigmoid(net(us, them)) - target) ** 2).mean()

    def validation():
        with torch.no_grad():
            return np.mean([loss_on(torch.arange(s, min(s + a.batch, len(cp)))).item()
                            for s in range(n_train, len(cp), a.batch)])

    if a.init and not done:
        print(f"validation before training {validation():.5f}  (your starting network)")

    for epoch in range(done, a.epochs):
        order = torch.randperm(n_train)
        total = 0.0
        for start in range(0, n_train, a.batch):
            sel = order[start:start + a.batch]
            loss = loss_on(sel)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():              # keeps the integer version from overflowing
                if a.king:
                    net.limit()
                net.ft.weight.clamp_(-1.98, 1.98)
                net.bias.clamp_(-1.98, 1.98)
                net.out.weight.clamp_(-1.98, 1.98)
            total += loss.item() * len(sel)
        sched.step()
        val = validation()
        export(net, os.path.join(a.out, f"chessbot{tag}.nnue"))
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "done": epoch + 1, "epochs": a.epochs, "positions": len(cp)}, checkpoint)
        print(f"epoch {epoch + 1}/{a.epochs}  train {total / n_train:.5f}  validation {val:.5f}",
              flush=True)

if __name__ == "__main__":
    main()
