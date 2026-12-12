"""Linear probes on a Boop GPT's residual stream, for one or more checkpoints.

    .venv/Scripts/python scripts/gpt_probe.py runs/gpt_r6x256/ckpt_*.pt --out runs/gpt_r6x256/probes.csv

For each held-out game, the residual stream at position t (after BOS and the first t moves) is
probed for the state after t moves, i.e. the state the next move is played from:
  cell_rel : each cell as empty / my kitten / my cat / their kitten / their cat (player to move)
  cell_abs : the same with first / second player in place of mine / theirs
  pool     : each player's kittens and cats in hand (0..8), mine / theirs
One linear map per probe family, trained with Adam on 80% of games, scored on the other 20%.
Reported: accuracy over all cells, over occupied cells only, and exact pool-count accuracy.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boop import fast, gpt  # noqa: E402


@njit(cache=True)
def states(seqs, length):
    """Per position (t = 0..length-1 for each game, concatenated): board (36) in absolute values
    0..4, pools (4: p0 kit, p0 cat, p1 kit, p1 cat) and the player to move."""
    n_pos = length.sum()
    board = np.zeros((n_pos, 36), dtype=np.int64)
    pools = np.zeros((n_pos, 4), dtype=np.int64)
    mover = np.zeros(n_pos, dtype=np.int64)
    k = 0
    for i in range(seqs.shape[0]):
        s = fast.new_state()
        for t in range(length[i]):
            board[k] = s[:36]
            pools[k] = s[36:40]
            mover[k] = s[40]
            k += 1
            fast.play(s, seqs[i, t + 1], 200)
    return board, pools, mover


def targets(board, pools, mover):
    v = board
    owner, kind = (v - 1) // 2, (v - 1) % 2
    rel = np.where(v == 0, 0, 1 + kind + 2 * (owner != mover[:, None]))
    m = mover[:, None]
    pool_rel = np.where(m == 0, pools, pools[:, [2, 3, 0, 1]])  # my kit, my cat, their kit, their cat
    return dict(cell_rel=rel, cell_abs=v, pool=pool_rel)


@torch.no_grad()
def activations(model, seqs, length, bs=64):
    """Residual stream after embedding and each block at every move position: (layers+1, n_pos, d)."""
    outs = []
    for i in range(0, len(seqs), bs):
        b = np.arange(i, min(i + bs, len(seqs)))
        T = int(length[b].max())
        x = torch.from_numpy(seqs[b, :T].astype(np.int64))
        _, resid = model(x, return_resid=True)
        keep = torch.arange(T)[None, :] < torch.from_numpy(length[b])[:, None]
        outs.append(torch.stack([r[keep] for r in resid]))
    return torch.cat(outs, 1)


def fit_probe(Xtr, Ytr, Xte, Yte, n_cls, epochs=20, bs=2048, lr=1e-2):
    """Linear probe for Y (n, k) with n_cls classes per output; returns predictions on Xte."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    k = Ytr.shape[1]
    W = torch.nn.Linear(Xtr.shape[1], k * n_cls)
    opt = torch.optim.Adam(W.parameters(), lr=lr)
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), generator=g)
        for j in range(0, len(Xtr), bs):
            idx = perm[j:j + bs]
            loss = F.cross_entropy(W(Xtr[idx]).view(-1, k, n_cls).transpose(1, 2), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        for gr in opt.param_groups:
            gr["lr"] *= 0.8
    with torch.no_grad():
        return W(Xte).view(-1, k, n_cls).argmax(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--games", default="data/random_1m.npz", help="the last --n games are used")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    seqs, length = gpt.load_games(a.games)
    seqs, length = np.ascontiguousarray(seqs[-a.n:]), np.ascontiguousarray(length[-a.n:])
    tg = {k: torch.from_numpy(v) for k, v in targets(*states(seqs, length)).items()}
    game_of = np.repeat(np.arange(a.n), length)
    tr = torch.from_numpy(game_of < int(0.8 * a.n))
    te = ~tr
    occ = tg["cell_abs"][te] != 0
    base_cell = (tg["cell_rel"][te] == 0).float().mean().item()
    print(f"{int(tr.sum()):,} train / {int(te.sum()):,} test positions; "
          f"always-empty baseline {base_cell:.3f}; occupied cells {occ.float().mean().item():.3f}", flush=True)

    pool_base = [(tg["pool"][te][:, j] == tg["pool"][tr][:, j].mode().values).float().mean().item()
                 for j in range(4)]
    print("pool majority baseline (my kit, my cat, their kit, their cat): "
          + " ".join(f"{b:.2f}" for b in pool_base), flush=True)
    rows = []
    for path in a.ckpts:
        model = gpt.load(path)
        A = activations(model, seqs, length)
        for layer in range(A.shape[0]):
            X = A[layer]
            r = dict(ckpt=Path(path).stem, layer=layer)
            for name, n_cls in (("cell_rel", 5), ("cell_abs", 5)):
                Y = tg[name]
                p = fit_probe(X[tr], Y[tr], X[te], Y[te], n_cls)
                ok = p == Y[te]
                r[name] = ok.float().mean().item()
                r[name + "_occ"] = ok[occ].float().mean().item()
                if name == "cell_rel":
                    r["empty_vs_occ"] = ((p != 0) == occ).float().mean().item()
            p = fit_probe(X[tr], tg["pool"][tr], X[te], tg["pool"][te], 9)
            ok = (p == tg["pool"][te]).float().mean(0)
            r.update(pool_my_kit=ok[0].item(), pool_my_cat=ok[1].item(),
                     pool_their_kit=ok[2].item(), pool_their_cat=ok[3].item())
            rows.append(r)
            print(f"{r['ckpt']:12s} L{layer}  cell_rel {r['cell_rel']:.3f} (occ {r['cell_rel_occ']:.3f})  empty/occ {r['empty_vs_occ']:.3f}  "
                  f"cell_abs {r['cell_abs']:.3f} (occ {r['cell_abs_occ']:.3f})  pools "
                  f"{r['pool_my_kit']:.2f} {r['pool_my_cat']:.2f} {r['pool_their_kit']:.2f} "
                  f"{r['pool_their_cat']:.2f}", flush=True)
        if a.out:
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
