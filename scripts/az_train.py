"""AlphaZero-style training: self-play with the current network, train on the replay buffer, repeat.

Each generation:
  1. play --games self-play games (batched PUCT search, Dirichlet noise at the root, moves sampled
     in proportion to visits for the first --temp-moves moves, playout cap randomization);
  2. add the recorded positions to the replay buffer (the most recent --window-max positions);
  3. train for about --train-ratio passes' worth of the new positions, sampled from the window;
  4. save the network (gen_NNNN.pt and latest.pt) and the buffer, and append to log.csv;
  5. every --eval-every generations, play matches against built-in players (eval.csv).

Stop with Ctrl-C at any time; rerun with the same --run to resume from the last generation.

Example (a short smoke run):
    .venv/Scripts/python scripts/az_train.py --run smoke --hours 1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boop import fast  # noqa: E402
from boop.az import net as aznet  # noqa: E402
from boop.az.play import NetPlayer, SearchParams, make_player, match, self_play  # noqa: E402
from boop.az.search import N_ACTIONS, N_PLANES, REC_LEN, encode_batch  # noqa: E402
from boop.engine import N_CELLS  # noqa: E402


class Buffer:
    """Ring buffer of training positions: records (int8), policy targets (float16), values."""

    def __init__(self, size: int):
        self.size = size
        self.recs = np.zeros((size, REC_LEN), np.int8)
        self.pis = np.zeros((size, N_ACTIONS), np.float16)
        self.zs = np.zeros(size, np.float32)
        self.total = 0  # positions ever added

    def add(self, recs, pis, zs):
        for i in range(0, len(recs), self.size):  # (in case one batch is bigger than the buffer)
            r, p, z = recs[i:i + self.size], pis[i:i + self.size], zs[i:i + self.size]
            idx = (self.total + np.arange(len(r))) % self.size
            self.recs[idx], self.pis[idx], self.zs[idx] = r, p, z
            self.total += len(r)

    def sample(self, window: int, n: int, rng):
        window = min(window, self.total, self.size)
        idx = (self.total - 1 - rng.integers(window, size=n)) % self.size
        return self.recs[idx], self.pis[idx].astype(np.float32), self.zs[idx]

    def save(self, path: Path):
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, recs=self.recs, pis=self.pis, zs=self.zs, total=self.total)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, size: int):
        d = np.load(path)
        old = len(d["zs"])
        b = cls(size)
        total = int(d["total"])
        n = min(total, old)
        order = (total - n + np.arange(n)) % old  # oldest to newest
        b.add(d["recs"][order], d["pis"][order], d["zs"][order])
        b.total = total
        return b


def train_steps(net, opt, buf: Buffer, steps: int, batch: int, window: int, rng):
    net.train()
    X = np.zeros((batch, N_PLANES, N_CELLS), np.float32)
    M = np.zeros((batch, N_ACTIONS), np.bool_)
    lp_sum = lv_sum = 0.0
    for _ in range(steps):
        recs, pis, zs = buf.sample(window, batch, rng)
        encode_batch(recs, X, M)
        x = torch.from_numpy(X).view(-1, N_PLANES, 6, 6)
        logits, v = net(x)
        logits = logits.masked_fill(~torch.from_numpy(M), -1e9)
        loss_p = -(torch.from_numpy(pis) * F.log_softmax(logits, 1)).sum(1).mean()
        loss_v = F.mse_loss(v, torch.from_numpy(zs))
        loss = loss_p + loss_v
        opt.zero_grad()
        loss.backward()
        opt.step()
        lp_sum += loss_p.item()
        lv_sum += loss_v.item()
    net.eval()
    return lp_sum / max(1, steps), lv_sum / max(1, steps)


def append_csv(path: Path, row: dict):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name; files go in runs/<run>/")
    ap.add_argument("--gens", type=int, default=10**9, help="stop after this many generations (total)")
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours (this session)")
    # network (only used when starting a new run)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--channels", type=int, default=32)
    # self-play
    ap.add_argument("--games", type=int, default=512, help="self-play games per generation")
    ap.add_argument("--slots", type=int, default=256, help="games played side by side")
    ap.add_argument("--sims", type=int, default=160, help="simulations for a full (recorded) search")
    ap.add_argument("--sims-fast", type=int, default=32, help="simulations for a cheap (unrecorded) search")
    ap.add_argument("--p-full", type=float, default=0.25, help="probability a move gets a full search")
    ap.add_argument("--temp-moves", type=int, default=12)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--fpu-red", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--eps", type=float, default=0.25)
    # training
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--train-ratio", type=float, default=4.0,
                    help="positions trained on per new position (sampled from the window)")
    ap.add_argument("--window-min", type=int, default=50_000)
    ap.add_argument("--window-max", type=int, default=500_000)
    # evaluation
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=100)
    ap.add_argument("--eval-sims", type=int, default=100)
    ap.add_argument("--eval-vs", nargs="+", default=["mcts1600", "gen-5", "gen-20"],
                    help="built-in players, path/to/net.pt[:sims], or gen-K: this run K generations ago "
                         "(searching --eval-sims; skipped until that generation exists)")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch threads")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    run = Path("runs") / a.run
    run.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed + int(time.time()))
    latest = run / "latest.pt"

    if latest.exists():
        net, ck = aznet.load(latest, with_extra=True)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
        opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:  # command-line lr / wd win over the saved ones
            g["lr"], g["weight_decay"] = a.lr, a.wd
        gen = ck["gen"]
        buf = Buffer.load(run / "buffer.npz", a.window_max)
        print(f"resumed {run} at generation {gen}, {buf.total:,} positions so far")
    else:
        torch.manual_seed(a.seed)
        net = aznet.BoopNet(a.blocks, a.channels)
        net.eval()
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
        gen = 0
        buf = Buffer(a.window_max)
        aznet.save(net, run / "gen_0000.pt", gen=0)
        print(f"new run {run}: {sum(p.numel() for p in net.parameters()):,} parameters")
    with open(run / f"args_gen{gen:04d}.json", "w") as f:
        json.dump(vars(a), f, indent=1)

    sp = SearchParams(c_puct=a.c_puct, fpu_red=a.fpu_red, alpha=a.alpha, eps=a.eps,
                      temp_moves=a.temp_moves, sims_fast=a.sims_fast, p_full=a.p_full)
    eval_sp = SearchParams(c_puct=a.c_puct, fpu_red=a.fpu_red)
    t_start = time.time()
    while gen < a.gens and (a.hours is None or time.time() - t_start < a.hours * 3600):
        gen += 1
        t0 = time.time()
        d = self_play(net, a.games, a.sims, sp, slots=a.slots)
        t_sp = time.time() - t0
        buf.add(d["recs"], d["pis"], d["zs"])
        n_new = len(d["zs"])
        window = min(a.window_max, max(a.window_min, buf.total // 2))
        steps = math.ceil(a.train_ratio * n_new / a.batch)
        t1 = time.time()
        lp, lv = train_steps(net, opt, buf, steps, a.batch, window, rng)
        t_tr = time.time() - t1
        aznet.save(net, run / f"gen_{gen:04d}.pt", gen=gen)
        aznet.save(net, latest, gen=gen, opt=opt.state_dict())
        buf.save(run / "buffer.npz")

        kinds = np.bincount(d["kind"], minlength=len(fast.WIN_KINDS))
        row = {
            "gen": gen, "time": round(time.time() - t_start, 1), "games": a.games, "positions": n_new,
            "total_positions": buf.total, "window": min(window, buf.total), "steps": steps,
            "mean_len": round(d["length"].mean(), 1), "p0_win": round((d["result"] == 0).mean(), 3),
            **{f"k_{fast.WIN_KINDS[i]}": int(kinds[i]) for i in range(1, len(kinds))},
            "loss_p": round(lp, 4), "loss_v": round(lv, 4),
            "selfplay_s": round(t_sp, 1), "train_s": round(t_tr, 1),
        }
        append_csv(run / "log.csv", row)
        print(f"gen {gen:4d}  {row['time'] / 60:6.1f} min  len {row['mean_len']:5.1f}  "
              f"p0 {row['p0_win']:.2f}  loss_p {lp:.3f}  loss_v {lv:.3f}  "
              f"selfplay {t_sp:5.1f}s ({a.games / t_sp:.1f} games/s)  train {t_tr:5.1f}s ({steps} steps)",
              flush=True)

        if a.eval_every and gen % a.eval_every == 0:
            t2 = time.time()
            out = {"gen": gen, "time": round(time.time() - t_start, 1)}
            me = NetPlayer(net, a.eval_sims)
            for opp in a.eval_vs:
                if opp.startswith("gen-"):
                    k = gen - int(opp[4:])
                    if k < 0:
                        out[opp] = ""
                        continue
                    other = NetPlayer(aznet.load(run / f"gen_{k:04d}.pt"), a.eval_sims)
                    sp_vs = SearchParams(c_puct=a.c_puct, fpu_red=a.fpu_red, open_random=2)
                else:
                    other = make_player(opp, a.eval_sims)
                    sp_vs = eval_sp
                w, _, _ = match(me, other, a.eval_games, sp_vs, slots=a.slots)
                out[opp] = round(((w == 0).sum() + 0.5 * (w == 2).sum()) / len(w), 3)
            append_csv(run / "eval.csv", out)
            print(f"    eval ({a.eval_sims} sims, {time.time() - t2:.0f}s): "
                  + "  ".join(f"{k} {v:.2f}" for k, v in out.items() if k not in ("gen", "time") and v != ""), flush=True)


if __name__ == "__main__":
    main()
