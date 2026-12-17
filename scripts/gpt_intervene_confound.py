"""Are the side effects of mean-difference edits caused by what the class means mix in (mainly game
stage)? Same edits as gpt_intervene.py --layers 4,5,6,7, with these directions per cell:

  mean       mean(occupied) - mean(empty), as before
  shared     only the part common to all 36 cells (the average direction)
  own        mean with that common part projected out
  regress    occupancy coefficient from a joint regression on all cells, move number and cats in hand
  random     random directions with the lengths of `mean`

    .venv/Scripts/python scripts/gpt_intervene_confound.py runs/gpt_r8x512_c/final.pt [layers, default 4,5,6,7]

Reported per direction and beta: median target (% of a typical legal cell), others moved (total
variation on the other tokens, renormalised), and two parts of it: `cells` (TV of which other cell,
ignoring piece kind) and `cat` (signed change in the share of the other moves that play a cat).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boop import gpt  # noqa: E402
from scripts.gpt_intervene import resid_at  # noqa: E402
from scripts.gpt_probe import states  # noqa: E402

LAYERS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [4, 5, 6, 7]
NF, N = 1600, 500
BETAS = {"mean": [.25, .375, .5, .75], "own": [.25, .375, .5, .75, 1], "regress": [.5, .75, 1, 1.5, 2],
         "shared": [.5], "random": [.5]}
torch.set_num_threads(6)
torch.manual_seed(0)
rng = np.random.default_rng(0)
ckpt = sys.argv[1]
model = gpt.load(ckpt)
seqs, length = gpt.load_games("data/eval_random_2k.npz")
seqs, length = np.ascontiguousarray(seqs[-2000:]), np.ascontiguousarray(length[-2000:])
legal = gpt.legal_masks(seqs, length)
board, pools, mover = states(seqs, length)
occ = torch.from_numpy(board != 0)
game = np.repeat(np.arange(len(seqs)), length)
pos_t = np.concatenate([np.arange(n) for n in length])
fit = torch.from_numpy(game < NF)
full, rows = resid_at(model, seqs, length, LAYERS)

own_pool = np.where(mover[:, None] == 0, pools, pools[:, [2, 3, 0, 1]])
t_bin = torch.from_numpy(np.minimum(pos_t // 4, 20))
Z = torch.cat([occ.float(), torch.from_numpy(own_pool[:, [1, 3]]).float(), F.one_hot(t_bin, 21).float()], 1)[fit].double()
G = Z.T @ Z + 1e-3 * torch.eye(Z.shape[1], dtype=torch.double)
off = ~torch.eye(36, dtype=torch.bool)
D = {k: {} for k in BETAS}
for la in LAYERS:
    X, O = rows[la][fit], occ[fit].float()
    m = (O.T @ X) / O.sum(0)[:, None] - ((1 - O).T @ X) / (1 - O).sum(0)[:, None]
    u = F.normalize(m.mean(0), dim=0)
    D["mean"][la] = m
    D["shared"][la] = (m @ u)[:, None] * u
    D["own"][la] = m - D["shared"][la]
    D["regress"][la] = torch.linalg.solve(G, Z.T @ X.double())[:36].float()
    r = torch.randn_like(m)
    D["random"][la] = F.normalize(r, dim=1) * m.norm(dim=1, keepdim=True)
    late = F.normalize(X[t_bin[fit] >= 10].mean(0) - X[t_bin[fit] <= 2].mean(0), dim=0)
    nm = {k: F.normalize(D[k][la], dim=1) for k in ("mean", "own", "regress")}
    print(f"layer {la}: " + "; ".join(
        f"{k} |d| {D[k][la].norm(dim=1).mean():.1f}, cos between cells {(n @ n.T)[off].mean():.2f}, "
        f"cos with late-early {(n @ late).mean():.2f}" for k, n in nm.items()), flush=True)
del rows

with torch.no_grad():
    P = []
    for i in range(NF, len(seqs), 64):
        x = torch.from_numpy(seqs[i:i + 64].astype(np.int64))
        keep = torch.arange(x.shape[1])[None, :] < torch.from_numpy(length[i:i + 64])[:, None]
        P.append(F.softmax(model(x), -1)[keep])
    P = torch.cat(P).numpy()
test = np.nonzero(game >= NF)[0]
items = {"erase": [], "fill": []}
for k in rng.permutation(test):
    g, t, c = game[k], pos_t[k], int(rng.integers(36))
    toks = [2 + kd * 36 + c for kd in range(2) if pools[k, 2 * mover[k] + kd] > 0]
    lg = legal[g, t]
    mv = np.nonzero(lg[2:74])[0]
    if not toks or not len(mv):
        continue
    typ = P[k - test[0]][lg].sum() / len(set((mv % 36).tolist()))
    ratio = P[k - test[0]][toks].sum() / typ
    key = "erase" if board[k, c] and ratio < .05 else "fill" if not board[k, c] and lg[toks].all() and ratio >= .5 else None
    if key and len(items[key]) < N:
        items[key].append((g, t, c, toks, typ))
    if min(map(len, items.values())) >= N:
        break


@torch.no_grad()
def run(its, dirs, scale):
    out = []
    for j in range(0, len(its), 64):
        ch = its[j:j + 64]
        T = max(i[1] for i in ch) + 1
        r, t = torch.arange(len(ch)), torch.tensor([i[1] for i in ch])
        c = torch.tensor([i[2] for i in ch])
        x = torch.stack([full[i[0], :T] for i in ch]).clone()
        for la in range(LAYERS[0], len(model.blocks) + 1):
            if la > LAYERS[0]:
                x = model.blocks[la - 1](x)
            if dirs and la in dirs:
                x[r, t] += scale * dirs[la][c]
        out.append(F.softmax(model.head(model.ln(x[r, t])), -1))
    return torch.cat(out).double().numpy()


def others(p, its):
    q = p.copy()
    for i, it in enumerate(its):
        q[i, it[3]] = 0
    return q / q.sum(1, keepdims=True)


res = []
for key, its in items.items():
    its.sort(key=lambda i: i[1])
    typ = np.array([i[4] for i in its])
    tv = lambda a, b: .5 * np.abs(a - b).sum(1).mean()  # noqa: E731
    q0 = others(run(its, None, 0), its)
    cells = lambda q: q[:, 2:38] + q[:, 38:74]  # noqa: E731
    print(f"\n{key}: {len(its)} cases\n  {'dir':8s} beta   median     mean   others   cells     cat")
    for name, betas in BETAS.items():
        for b in betas:
            p = run(its, D[name], -b if key == "erase" else b)
            q = others(p, its)
            tgt = np.array([p[i, it[3]].sum() for i, it in enumerate(its)]) / typ
            row = [np.median(tgt), tgt.mean(), tv(q0, q), tv(cells(q0), cells(q)),
                   (q[:, 38:74].sum(1) - q0[:, 38:74].sum(1)).mean()]
            res.append([key, name, b, *map(float, row)])
            print(f"  {name:8s} {b:4.2f} " + " ".join(f"{v:8.1%}" for v in row), flush=True)
Path(ckpt).with_name("intervene_confound.json").write_text(json.dumps(res))
