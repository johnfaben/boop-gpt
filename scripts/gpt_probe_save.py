"""Fit the relative board and pool probes at every layer of one checkpoint and save them, for the
web probe viewer (web/server.py --gpt).

    .venv/Scripts/python scripts/gpt_probe_save.py runs/gpt_r8x512_c/final.pt

Probes are the same as in gpt_probe.py: cell_rel (36 cells x 5 classes: empty / my kitten / my cat
/ their kitten / their cat, for the player to move) and pool (my kit, my cat, their kit, their cat,
9 classes each: 0..8). They are fitted on the first 80% of --games and scored on the rest. The
weights are saved in raw residual units, so a probe is just  logits = resid @ W.T + b.

Output (default: probes_rel.pt next to the checkpoint):
    {"ckpt": path, "layers": n_layers + 1,
     "cell_W": (L+1, 180, d), "cell_b": (L+1, 180),   # reshaped to (36, 5) per position
     "pool_W": (L+1, 36, d),  "pool_b": (L+1, 36),    # reshaped to (4, 9)
     "acc": [{layer, cell_rel, cell_rel_occ, empty_vs_occ, pool}]}
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boop import gpt  # noqa: E402
from scripts.gpt_probe import activations, states, targets  # noqa: E402


def fit(Xtr, Ytr, n_cls, epochs=20, bs=2048, lr=1e-2):
    """Linear probe for Y (n, k), n_cls classes per output. Returns (W, b) in raw input units."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    k = Ytr.shape[1]
    lin = torch.nn.Linear(Z.shape[1], k * n_cls)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        perm = torch.randperm(len(Z), generator=g)
        for j in range(0, len(Z), bs):
            idx = perm[j:j + bs]
            loss = F.cross_entropy(lin(Z[idx]).view(-1, k, n_cls).transpose(1, 2), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        for gr in opt.param_groups:
            gr["lr"] *= 0.8
    with torch.no_grad():
        W = lin.weight / sd
        b = lin.bias - W @ mu
    return W, b


def predict(X, W, b, k, n_cls):
    return (X @ W.T + b).view(-1, k, n_cls).argmax(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--games", default="data/eval_random_2k.npz")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    seqs, length = gpt.load_games(a.games)
    seqs, length = np.ascontiguousarray(seqs[-a.n:]), np.ascontiguousarray(length[-a.n:])
    n = len(seqs)
    tg = {k: torch.from_numpy(v) for k, v in targets(*states(seqs, length)).items()}
    game_of = np.repeat(np.arange(n), length)
    tr = torch.from_numpy(game_of < int(0.8 * n))
    te = ~tr
    occ = tg["cell_rel"][te] != 0
    print(f"{int(tr.sum()):,} train / {int(te.sum()):,} test positions", flush=True)

    model = gpt.load(a.ckpt)
    A = activations(model, seqs, length)
    out = {"ckpt": a.ckpt, "layers": A.shape[0], "cell_W": [], "cell_b": [], "pool_W": [], "pool_b": [], "acc": []}
    for layer in range(A.shape[0]):
        X = A[layer]
        Wc, bc = fit(X[tr], tg["cell_rel"][tr], 5)
        Wp, bp = fit(X[tr], tg["pool"][tr], 9)
        pc = predict(X[te], Wc, bc, 36, 5)
        pp = predict(X[te], Wp, bp, 4, 9)
        ok = pc == tg["cell_rel"][te]
        r = dict(layer=layer, cell_rel=ok.float().mean().item(), cell_rel_occ=ok[occ].float().mean().item(),
                 empty_vs_occ=((pc != 0) == occ).float().mean().item(),
                 pool=(pp == tg["pool"][te]).float().mean(0).tolist())
        out["acc"].append(r)
        for key, v in (("cell_W", Wc), ("cell_b", bc), ("pool_W", Wp), ("pool_b", bp)):
            out[key].append(v.detach().clone())
        print(f"L{layer}  cell_rel {r['cell_rel']:.3f} (occ {r['cell_rel_occ']:.3f})  "
              f"empty/occ {r['empty_vs_occ']:.3f}  pools " + " ".join(f"{x:.2f}" for x in r["pool"]), flush=True)
    for key in ("cell_W", "cell_b", "pool_W", "pool_b"):
        out[key] = torch.stack(out[key])
    path = a.out or str(Path(a.ckpt).with_name("probes_rel.pt"))
    torch.save(out, path)
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
