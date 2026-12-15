"""Do the board probes transfer zero-shot between layers (as in Nanda's Othello-GPT write-up)?

    .venv/Scripts/python scripts/gpt_probe_transfer.py runs/gpt_r8x512_c/final.pt

Takes the per-layer probes saved by gpt_probe_save.py and scores every one on every layer's residual
stream, using only the games the probes were not fitted on. No refitting. Grids are [probe from layer i][tested at
layer j]:
    occ       occupied cells with the right piece (5-class prediction)
    empty     empty cells called empty (read with occ: a probe can trade one for the other)
    owner     mine v theirs on occupied cells, ignoring the empty class (chance is about 0.5)
    *_centred the same after shifting each layer's mean onto the probe's own layer; not zero-shot,
              it shows how much of a failure is only a constant offset
Cosines between layers, averaged over cells, for the mine - theirs direction:
    cos_mean  difference of class means (roughly: what the model has written)
    cos_probe difference of probe weights (what is best to read; also avoids interference)
    cos_mean_other_cell  baseline: the same, between different cells
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boop import gpt  # noqa: E402
from scripts.gpt_probe import activations, states, targets  # noqa: E402


def score(logits, Y):
    occ = Y != 0
    ok = logits.argmax(-1) == Y
    mine = logits[..., 1:3].logsumexp(-1) > logits[..., 3:5].logsumexp(-1)
    return ok[occ].float().mean().item(), ok[~occ].float().mean().item(), (mine == (Y <= 2))[occ].float().mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--games", default="data/eval_random_2k.npz")
    ap.add_argument("--n", type=int, default=2000, help="must match gpt_probe_save.py, for the same split")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    P = torch.load(Path(a.ckpt).with_name("probes_rel.pt"))
    seqs, length = gpt.load_games(a.games)
    seqs, length = np.ascontiguousarray(seqs[-a.n:]), np.ascontiguousarray(length[-a.n:])
    Y = torch.from_numpy(targets(*states(seqs, length))["cell_rel"])
    tr = torch.from_numpy(np.repeat(np.arange(len(seqs)), length) < int(0.8 * len(seqs)))
    Ytr, Yte = Y[tr], Y[~tr]
    A = activations(gpt.load(a.ckpt), seqs, length)
    L = A.shape[0]

    Xte, mu, dirs = [], [], []
    mine, theirs = ((Ytr == 1) | (Ytr == 2)).float(), (Ytr >= 3).float()
    for j in range(L):
        X = A[j][tr].float()
        mu.append(X.mean(0))
        dirs.append((mine.T @ X) / mine.sum(0)[:, None] - (theirs.T @ X) / theirs.sum(0)[:, None])
        Xte.append(A[j][~tr].float())

    keys = ["occ", "empty", "owner", "occ_centred", "empty_centred", "owner_centred"]
    out = {k: [[0.0] * L for _ in range(L)] for k in keys}
    with torch.no_grad():
        for i in range(L):
            W, b = P["cell_W"][i], P["cell_b"][i]
            for j in range(L):
                z = Xte[j] @ W.T + b
                zc = z + W @ (mu[i] - mu[j])
                for k, v in zip(keys, score(z.view(-1, 36, 5), Yte) + score(zc.view(-1, 36, 5), Yte)):
                    out[k][i][j] = v

    D = F.normalize(torch.stack(dirs), dim=-1)
    W = P["cell_W"].view(L, 36, 5, -1)
    R = F.normalize(W[:, :, 1:3].mean(2) - W[:, :, 3:5].mean(2), dim=-1)
    C = torch.einsum("icd,jkd->ijck", D, D)
    off = ~torch.eye(36, dtype=torch.bool)
    out["cos_mean"] = C.diagonal(dim1=2, dim2=3).mean(-1).tolist()
    out["cos_mean_other_cell"] = C[:, :, off].mean(-1).tolist()
    out["cos_probe"] = torch.einsum("icd,jcd->ij", R, R).div(36).tolist()
    out["resid_norm"] = [(x - m).norm(dim=1).mean().item() for x, m in zip(Xte, mu)]

    for k, v in out.items():
        print(f"\n{k}")
        for i, row in enumerate(v if isinstance(v[0], list) else [v]):
            print(f"  {i}: " + " ".join(f"{x:6.2f}" for x in row))
    path = a.out or str(Path(a.ckpt).with_name("probe_transfer.json"))
    Path(path).write_text(json.dumps(out))
    print(f"\n{len(Yte):,} test positions; saved {path}")


if __name__ == "__main__":
    main()
