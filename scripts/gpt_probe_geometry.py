"""How does the binary empty/full direction relate to the 5-class board probe's directions?

    .venv/Scripts/python scripts/gpt_probe_geometry.py runs/gpt_r8x512_c/final.pt

Uses the probes saved by gpt_probe_save.py. Per layer, averaged over the 36 cells:
  cos     cosine: binary probe direction v (mean of the 4 piece weights - empty weight)
  inspan  share of the binary direction's squared length inside the span of the 4 (piece - empty)
          weight differences (a random direction would give 4/d)
  corr    correlation of the two directions' scores on held-out positions
  bal5/bal2  balanced empty/full accuracy of the 5-class probe / the binary probe
Class means (piece - empty), fitted on the training games:
  pieces  mean cosine between the four (piece - empty) directions
  type    cosine: (my cat - my kitten) v (their cat - their kitten)
  owner   cosine: (my kitten - their kitten) v (my cat - their cat)
  full/owner/type/inter  share of the squared length of the four (piece - empty) vectors in each
          part of a 2x2 decomposition; inter = what "cat" or "mine" meaning different things adds
  wtype, wowner: as type and owner, from the probe weights
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boop import gpt  # noqa: E402
from scripts.gpt_probe import activations, states, targets  # noqa: E402

torch.set_num_threads(4)
ckpt = sys.argv[1]
P = torch.load(Path(ckpt).with_name("probes_rel.pt"))
seqs, length = gpt.load_games("data/eval_random_2k.npz")
seqs, length = np.ascontiguousarray(seqs[-2000:]), np.ascontiguousarray(length[-2000:])
Y = torch.from_numpy(targets(*states(seqs, length))["cell_rel"])
tr = torch.from_numpy(np.repeat(np.arange(len(seqs)), length) < int(0.8 * len(seqs)))
Yte, occ = Y[~tr], Y[~tr] != 0
A = activations(gpt.load(ckpt), seqs, length)
cos = lambda a, b: F.cosine_similarity(a, b, dim=-1).mean().item()  # noqa: E731
print("class counts per cell (train), min over cells:", [int((Y[tr] == k).sum(0).min()) for k in range(5)])

names = "cos inspan corr bal5 bal2 | pieces type owner | full owner type inter | wtype wowner"
print("layer " + " ".join(f"{n:>6}" if n != "|" else n for n in names.split()))
for L in range(A.shape[0]):
    W = P["cell_W"][L].view(36, 5, -1)
    b2 = F.normalize(P["dir_probe"][L], dim=-1)
    full5 = W[:, 1:].mean(1) - W[:, 0]
    Q = torch.linalg.qr((W[:, 1:] - W[:, :1]).transpose(1, 2)).Q
    inspan = torch.einsum("cdk,cd->ck", Q, b2).pow(2).sum(1).mean().item()
    Xte = A[L][~tr].float()
    s2, s5 = Xte @ b2.T, Xte @ full5.T
    z = lambda s: (s - s.mean(0)) / s.std(0)  # noqa: E731
    corr = (z(s2) * z(s5)).mean().item()
    pred = (Xte @ P["cell_W"][L].T + P["cell_b"][L]).view(-1, 36, 5).argmax(-1) != 0
    bal5 = (((pred & occ).sum(0) / occ.sum(0) + (~pred & ~occ).sum(0) / (~occ).sum(0)) / 2).mean().item()

    X, M = A[L][tr].float(), []
    for k in range(5):
        m = (Y[tr] == k).float()
        M.append((m.T @ X) / m.sum(0)[:, None])
    D = torch.stack(M[1:]) - M[0]  # my kitten, my cat, their kitten, their cat; minus empty
    pieces = np.mean([cos(D[i], D[j]) for i in range(4) for j in range(i)])
    parts = [D.mean(0), (D[0] + D[1] - D[2] - D[3]) / 4, (D[1] + D[3] - D[0] - D[2]) / 4,
             (D[0] - D[1] - D[2] + D[3]) / 4]
    e = torch.stack([p.pow(2).sum(-1) for p in parts])
    share = (e / e.sum(0)).mean(1).tolist()
    row = [cos(b2, full5), inspan, corr, bal5, P["acc"][L]["occ_bal"], None, pieces, cos(D[1] - D[0], D[3] - D[2]),
           cos(D[0] - D[2], D[1] - D[3]), None, *share, None,
           cos(W[:, 2] - W[:, 1], W[:, 4] - W[:, 3]), cos(W[:, 1] - W[:, 3], W[:, 2] - W[:, 4])]
    print(f"{L:>5} " + " ".join("|" if v is None else f"{v:6.2f}" for v in row), flush=True)

# Class means mix in whatever goes along with a piece (cats appear late in the game). So: regress the
# residual on all 36 x 4 piece indicators at once, plus the pools and move number, and repeat.
print("\nJoint regression on all cells + pools + move number (othercell = the same cosine between "
      "different cells; raw_* = class means, reg_* = regression)")
tt = targets(*states(seqs, length))
# cats in each pool only: a player's kittens + cats in hand + pieces on the board always make 8, so
# adding the kitten counts too would make the piece coefficients ambiguous
pool = torch.from_numpy(tt["pool"])[tr][:, [1, 3]].float()
t = torch.from_numpy(np.concatenate([np.arange(1, n + 1) for n in length]))[tr]
Z = torch.cat([F.one_hot(Y[tr].long(), 5)[:, :, 1:].flatten(1).float(), pool,
               F.one_hot((t // 4).clamp(max=20).long(), 21).float()], 1).double()
G = Z.T @ Z + 1e-3 * len(Z) ** 0.5 * torch.eye(Z.shape[1], dtype=torch.double)
off = ~torch.eye(36, dtype=torch.bool)


def other(a):
    a = F.normalize(a, dim=-1)
    return (a @ a.T)[off].mean().item()


print("layer raw_type_othercell reg_type_othercell | reg_pieces reg_type reg_owner | full owner type inter | cos(binary,reg_full)")
for L in range(1, A.shape[0]):
    X = A[L][tr].float()
    M = [((Y[tr] == k).float().T @ X) / (Y[tr] == k).sum(0)[:, None] for k in range(5)]
    B = torch.linalg.solve(G, Z.T @ X.double())[:144].float().view(36, 4, -1).transpose(0, 1)
    parts = [B.mean(0), (B[0] + B[1] - B[2] - B[3]) / 4, (B[1] + B[3] - B[0] - B[2]) / 4,
             (B[0] - B[1] - B[2] + B[3]) / 4]
    e = torch.stack([p.pow(2).sum(-1) for p in parts])
    share = (e / e.sum(0)).mean(1).tolist()
    pieces = np.mean([cos(B[i], B[j]) for i in range(4) for j in range(i)])
    print(f"{L:>5} {other(M[2] - M[1]):6.2f} {other(B[1] - B[0]):6.2f} | {pieces:6.2f} {cos(B[1] - B[0], B[3] - B[2]):6.2f} "
          f"{cos(B[0] - B[2], B[1] - B[3]):6.2f} | " + " ".join(f"{x:6.2f}" for x in share)
          + f" | {cos(P['dir_probe'][L], parts[0]):6.2f}", flush=True)
