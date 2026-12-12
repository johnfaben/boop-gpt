"""Occupancy interventions on a Boop GPT: does editing one layer's residual along a cell's
"occupied" direction change which moves the model thinks are legal?

    .venv/Scripts/python scripts/gpt_intervene.py runs/gpt_r8x512_c/final.pt --layer 5

Directions: for each cell c, at layer L, the mean residual when c is occupied minus the mean when
it is empty (d_c), fitted on the first games of --games. A per-cell binary logistic probe on the
same games gives the occupancy read-out accuracy and a second direction to compare (--dir probe).

Interventions on held-out games, one position and one cell at a time, at that position only:
  erase : c is occupied; add -beta * d_c, run the remaining blocks, and measure the probability
          now put on moves to c (only piece kinds the mover still has in hand).
  fill  : c is empty and legal; add +beta * d_c and measure how far moves to c are suppressed.
Controls: a random direction with the same norm as d_c. Specificity: total variation distance
between the clean and edited distributions over all other tokens (each renormalised), so a clean
edit changes the target cell's moves and little else.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boop import gpt  # noqa: E402
from scripts.gpt_probe import states  # noqa: E402


@torch.no_grad()
def resid_at(model, seqs, length, layers, bs=64):
    """Residual after layers[0] blocks as (n_games, w, d), plus per-position rows (n_pos, d) for
    each layer in `layers`."""
    full, rows = [], {la: [] for la in layers}
    for i in range(0, len(seqs), bs):
        b = np.arange(i, min(i + bs, len(seqs)))
        x = torch.from_numpy(seqs[b].astype(np.int64))
        _, resid = model(x, return_resid=True)
        full.append(resid[layers[0]])
        keep = torch.arange(x.shape[1])[None, :] < torch.from_numpy(length[b])[:, None]
        for la in layers:
            rows[la].append(resid[la][keep])
    return torch.cat(full), {la: torch.cat(r) for la, r in rows.items()}


@torch.no_grad()
def run_from(model, x, layer):
    for blk in model.blocks[layer:]:
        x = blk(x)
    return model.head(model.ln(x))


def fit_binary(X, Y, epochs=20, bs=2048, lr=1e-2):
    """Per-cell logistic probes for Y (n, 36) in {0, 1}; returns (W (36, d) in raw units, b, mu, sd)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    lin = torch.nn.Linear(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    g = torch.Generator().manual_seed(0)
    Yf = Y.float()
    for _ in range(epochs):
        perm = torch.randperm(len(Z), generator=g)
        for j in range(0, len(Z), bs):
            idx = perm[j:j + bs]
            loss = F.binary_cross_entropy_with_logits(lin(Z[idx]), Yf[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        for gr in opt.param_groups:
            gr["lr"] *= 0.8
    W = lin.weight.detach() / sd  # logit = W @ x + b
    b = lin.bias.detach() - (lin.weight.detach() * mu / sd).sum(1)
    return W, b


@torch.no_grad()
def leak_report(model, seqs, length, legal, board, pools, mover, pos_game, pos_t, test, pred, nf, bs=64):
    """Unedited model, held-out positions: for every occupied cell whose piece kinds the mover still
    has in hand, the probability on moves to it, as a fraction of a typical legal cell's probability
    at that position. Split by whether the layer probe reads the cell as occupied, and by whether
    the cell's content changed on the last move (placed, pushed or removed)."""
    probs = []
    for i in range(nf, len(seqs), bs):
        b = np.arange(i, min(i + bs, len(seqs)))
        x = torch.from_numpy(seqs[b].astype(np.int64))
        p = F.softmax(model(x), -1)
        keep = torch.arange(x.shape[1])[None, :] < torch.from_numpy(length[b])[:, None]
        probs.append(p[keep])
    probs = torch.cat(probs).numpy()  # rows aligned with test positions
    test_k = np.nonzero(test)[0]
    ratio, probe_occ, changed = [], [], []
    for row, k in enumerate(test_k):
        g, t = pos_game[k], pos_t[k]
        lg = legal[g, t]
        mv = np.nonzero(lg[2:74])[0]
        n_cells = len(set((mv % 36).tolist()))
        if n_cells == 0:
            continue
        typical = probs[row][lg].sum() / n_cells
        kinds = [kd for kd in range(2) if pools[k, 2 * mover[k] + kd] > 0]
        if not kinds:
            continue
        for c in np.nonzero(board[k])[0]:
            toks = [2 + kd * 36 + c for kd in kinds]
            ratio.append(probs[row][toks].sum() / typical)
            probe_occ.append(bool(pred[row, c]))
            changed.append(t > 0 and board[k - 1, c] != board[k, c])
    r, po, ch = np.array(ratio), np.array(probe_occ), np.array(changed)
    srt = np.sort(r)[::-1]
    share = lambda f: srt[:max(1, int(len(srt) * f))].sum() / srt.sum()
    print(f"\nleak on occupied cells, {len(r):,} (position, cell) pairs; values are a fraction of a typical "
          f"legal cell's probability")
    print(f"  mean {r.mean():.3f}  median {np.median(r):.4f}  p75 {np.quantile(r, .75):.4f}  "
          f"p90 {np.quantile(r, .9):.3f}  p99 {np.quantile(r, .99):.3f}")
    print(f"  share of all leaked probability from the top 1% / 5% / 10% of pairs: "
          f"{share(.01):.2f} / {share(.05):.2f} / {share(.1):.2f}")
    print(f"  pairs above 0.5 (treated as at least half-legal): {(r > .5).mean():.3f}")
    for name, m in (("probe says occupied", po), ("probe says empty", ~po),
                    ("unchanged on last move", ~ch), ("changed on last move", ch)):
        if m.sum() == 0:
            continue
        print(f"  {name:24s} {m.mean():6.1%} of pairs  mean {r[m].mean():.3f}  median {np.median(r[m]):.4f}  "
              f"above 0.5 {(r[m] > .5).mean():.3f}  share of leak {r[m].sum() / r.sum():.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--games", default="data/eval_random_2k.npz")
    ap.add_argument("--layer", type=int, default=5, help="edit the residual after this many blocks")
    ap.add_argument("--layers", default=None,
                    help="comma list, e.g. 4,5,6,7: edit the same position after each of these blocks, each "
                         "with that layer's own direction (overrides --layer)")
    ap.add_argument("--fit-games", type=int, default=1600)
    ap.add_argument("--n", type=int, default=1000, help="interventions per kind (erase / fill)")
    ap.add_argument("--betas", default="0,1,1.5,2,3")
    ap.add_argument("--dir", default="mean", choices=["mean", "probe"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rand-beta", type=float, default=2.0, help="beta for the random-direction control")
    ap.add_argument("--leak", action="store_true",
                    help="no interventions: report how the unedited model's probability on occupied cells is spread")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    betas = [float(x) for x in a.betas.split(",")]

    model = gpt.load(a.ckpt)
    seqs, length = gpt.load_games(a.games)
    seqs, length = seqs[-2000:], length[-2000:]
    legal = gpt.legal_masks(seqs, length)  # (n, w+1, 77)
    board, pools, mover = states(seqs, length)
    occ = torch.from_numpy(board != 0)
    layers = sorted(int(x) for x in a.layers.split(",")) if a.layers else [a.layer]
    L = layers[0]

    nf = a.fit_games
    pos_game = np.repeat(np.arange(len(seqs)), length)
    pos_t = np.concatenate([np.arange(n) for n in length])
    full, rows_by = resid_at(model, seqs, length, layers)
    fit, test = pos_game < nf, pos_game >= nf
    Ot = occ[test]

    # directions per layer, and read-out accuracy. Every direction is scaled so that beta = 1 moves
    # the residual by the gap between the occupied and empty class means measured along it.
    D, pred = {}, None
    for la in layers:
        rows = rows_by[la]
        Xf, Of = rows[fit], occ[fit]
        mean_occ = torch.stack([Xf[Of[:, c]].mean(0) for c in range(36)])
        mean_emp = torch.stack([Xf[~Of[:, c]].mean(0) for c in range(36)])
        d_mean = mean_occ - mean_emp
        W, b = fit_binary(Xf, Of)
        pr = (rows[test] @ W.T + b) > 0
        if pred is None:
            pred = pr
        tpr = (pr & Ot).sum(0).float() / Ot.sum(0)
        tnr = (~pr & ~Ot).sum(0).float() / (~Ot).sum(0)
        bal = (tpr + tnr) / 2
        cos = F.cosine_similarity(W, d_mean, dim=1)
        u_m = d_mean / d_mean.norm(dim=1, keepdim=True)
        proj = rows[test] @ u_m.T
        mid = ((mean_occ + mean_emp) / 2 * u_m).sum(1)
        pm = proj > mid
        bal_m = (((pm & Ot).sum(0).float() / Ot.sum(0)) + ((~pm & ~Ot).sum(0).float() / (~Ot).sum(0))) / 2
        u_p = W / W.norm(dim=1, keepdim=True)
        gap_p = (d_mean * u_p).sum(1)
        print(f"layer {la}: binary probe balanced accuracy {bal.mean():.3f} (min {bal.min():.3f}); "
              f"mean-diff direction as a classifier {bal_m.mean():.3f}; cos(probe, mean-diff) {cos.mean():.2f}; "
              f"|d_mean| {d_mean.norm(dim=1).mean():.2f}, class gap along probe direction {gap_p.mean():.2f}, "
              f"residual norm {rows.norm(dim=1).mean():.1f}", flush=True)
        D[la] = d_mean if a.dir == "mean" else u_p * gap_p[:, None]
    del rows_by
    print(f"direction: {a.dir}; editing after blocks {layers}")
    if a.leak:
        leak_report(model, seqs, length, legal, board, pools, mover, pos_game, pos_t, test, pred, nf)
        return

    # unedited model's view of each held-out position, to select cases by what the model believes
    test_idx = np.nonzero(test)[0]
    k0 = test_idx[0]
    with torch.no_grad():
        P = []
        for i in range(nf, len(seqs), 64):
            bb = np.arange(i, min(i + 64, len(seqs)))
            x = torch.from_numpy(seqs[bb].astype(np.int64))
            keep = torch.arange(x.shape[1])[None, :] < torch.from_numpy(length[bb])[:, None]
            P.append(F.softmax(model(x), -1)[keep])
        P = torch.cat(P).numpy()

    # sample held-out (game, t, cell) items. ratio = probability on moves to the cell / a typical
    # legal cell's probability at that position. Confident full: ratio < 0.05; confident empty: >= 0.5.
    groups = {"erase, model sure it is full": [], "erase, model unsure": [],
              "fill, model sure it is empty": [], "fill, model unsure": []}
    cap = {"erase, model sure it is full": a.n, "erase, model unsure": a.n // 3,
           "fill, model sure it is empty": a.n, "fill, model unsure": a.n // 3}
    for k in rng.permutation(test_idx):
        g, t = pos_game[k], pos_t[k]
        c = int(rng.integers(36))
        kinds = [kd for kd in range(2) if pools[k, 2 * mover[k] + kd] > 0]
        mv = np.nonzero(legal[g, t, 2:74])[0]
        if not kinds or len(mv) == 0:
            continue
        toks = [2 + kd * 36 + c for kd in kinds]
        pr = P[k - k0]
        ratio = pr[toks].sum() / (pr[legal[g, t]].sum() / len(set((mv % 36).tolist())))
        if board[k, c] != 0:
            key = "erase, model sure it is full" if ratio < 0.05 else "erase, model unsure"
        elif legal[g, t, toks].all():
            key = "fill, model sure it is empty" if ratio >= 0.5 else "fill, model unsure"
        else:
            continue
        if len(groups[key]) < cap[key]:
            groups[key].append((g, t, c, toks))
        if all(len(groups[q]) >= cap[q] for q in groups):
            break

    def evaluate(its, sign, dirs, bs=256):
        """Returns per-item (target mass clean, target mass edited, TV on other tokens, typical legal-cell mass)."""
        out = []
        for j in range(0, len(its), bs):
            chunk = its[j:j + bs]
            T = max(t for _, t, _, _ in chunk) + 1
            x = torch.stack([full[g, :T] for g, _, _, _ in chunk]).clone()
            clean = run_from(model, x, L)
            with torch.no_grad():
                for la in range(L, len(model.blocks) + 1):
                    if la > L:
                        x = model.blocks[la - 1](x)
                    if la in dirs:
                        for r, (g, t, c, _) in enumerate(chunk):
                            x[r, t] += sign * dirs[la][c]
                edit = model.head(model.ln(x))
            for r, (g, t, c, toks) in enumerate(chunk):
                pc, pe = F.softmax(clean[r, t], -1), F.softmax(edit[r, t], -1)
                mask = torch.ones(gpt.VOCAB, dtype=torch.bool)
                mask[toks] = False
                qc, qe = pc[mask] / pc[mask].sum(), pe[mask] / pe[mask].sum()
                lg = torch.from_numpy(legal[g, t])
                cells = {tok_ - 2 - 36 * ((tok_ - 2) // 36) for tok_ in np.nonzero(legal[g, t])[0] if tok_ < 74}
                typical = (pc[lg].sum() / max(len(cells), 1)).item()
                out.append((pc[toks].sum().item(), pe[toks].sum().item(), 0.5 * (qc - qe).abs().sum().item(), typical))
        return np.array(out)

    rand = {}
    for la in layers:
        rr = torch.randn(36, D[la].shape[1])
        rand[la] = rr / rr.norm(dim=1, keepdim=True) * D[la].norm(dim=1, keepdim=True)
    print("\nValues are probability on moves to the edited cell as a % of a typical legal cell's probability"
          " at that position; 'others moved' is the total variation on all other tokens.")
    for key, its in groups.items():
        sign = -1.0 if key.startswith("erase") else 1.0
        print(f"\n{key}: {len(its)} cases")
        print(f"  {'dir':6s} {'beta':>5s}  {'before':>7s}  {'after mean':>10s}  {'after median':>12s}  {'others moved':>12s}")
        for name, dirs in (("cell", D), ("random", rand)):
            for beta in betas:
                if name == "random" and beta != a.rand_beta:
                    continue
                r = evaluate(its, sign * beta, dirs)
                before, after = r[:, 0] / r[:, 3], r[:, 1] / r[:, 3]
                print(f"  {name:6s} {beta:5.1f}  {before.mean():7.1%}  {after.mean():10.1%}  {np.median(after):12.1%}"
                      f"  {r[:, 2].mean():12.1%}", flush=True)


if __name__ == "__main__":
    main()
