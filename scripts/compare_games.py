"""Compare datasets of Boop games: how they end, what happens in them, and how varied they are.

Each dataset is an .npz from scripts/az_generate.py (moves uint8 padded with 0, length).
Every game is replayed on the Numba engine and every position measured. Prints a markdown table
with one column per dataset (and writes it to --md if given).

Example:
    .venv/Scripts/python scripts/compare_games.py data/random.npz data/az_policy_t1.npz --n 20000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boop import fast  # noqa: E402
from boop.az.search import _winning_move  # noqa: E402
from boop.engine import MAX_MOVES, MOVE_OFFSET, N_CELLS, SIZE  # noqa: E402

F_NAMES = ["moves", "pushed", "own_off", "opp_off", "grad_mover", "grad_opp", "cat_placed",
           "win_available", "win_taken", "blunder", "own_kittens", "own_cats", "opp_kittens",
           "opp_cats", "pieces_edge", "pieces", "cats_edge", "cats", "placed_edge", "n_legal"]
F = {n: i for i, n in enumerate(F_NAMES)}
EDGE = np.array([(c // SIZE) in (0, SIZE - 1) or (c % SIZE) in (0, SIZE - 1) for c in range(N_CELLS)])


@njit(cache=True)
def _off_by_owner(s, tok):
    """Pieces the move pushes off the board: (mover's, opponent's)."""
    t = tok - MOVE_OFFSET
    kind, cell = t // N_CELLS, t % N_CELLS
    p = s[fast.TO_MOVE]
    r0, c0 = cell // SIZE, cell % SIZE
    own = opp = 0
    for d in range(8):
        r, c = r0 + fast.DR[d], c0 + fast.DC[d]
        if r < 0 or r >= SIZE or c < 0 or c >= SIZE:
            continue
        v = s[r * SIZE + c]
        if v == 0 or (kind == 0 and (v - 1) % 2 == 1):
            continue
        r2, c2 = r + fast.DR[d], c + fast.DC[d]
        if r2 < 0 or r2 >= SIZE or c2 < 0 or c2 >= SIZE:
            if (v - 1) // 2 == p:
                own += 1
            else:
                opp += 1
    return own, opp


@njit(cache=True)
def _has_safe_move(s, buf, reply):
    """Does the player to move have a move that wins, or after which the opponent cannot win at once?"""
    n = fast.legal_moves(s, buf)
    p = s[fast.TO_MOVE]
    for k in range(n):
        s2 = s.copy()
        fast.play(s2, buf[k], MAX_MOVES)
        if s2[fast.RESULT] == p or (s2[fast.RESULT] == fast.ONGOING and not fast._opponent_can_win(s2, MAX_MOVES, reply)):
            return True
    return False


@njit(cache=True, parallel=True)
def game_features(moves, length, offsets, zob, edge):
    """Per-game feature sums (n, len(F_NAMES)), final result and win kind, and a Zobrist hash of
    every position before each move (flattened, game i's at offsets[i]:offsets[i] + length[i])."""
    n = moves.shape[0]
    feats = np.zeros((n, 20), np.float64)
    result = np.zeros(n, np.int64)
    kind = np.zeros(n, np.int64)
    hashes = np.zeros(offsets[-1], np.uint64)
    for i in prange(n):
        s = fast.new_state()
        buf = np.empty(72, np.int64)
        reply = np.empty(72, np.int64)
        for j in range(length[i]):
            tok = np.int64(moves[i, j])
            p = s[fast.TO_MOVE]
            # position features, from the point of view of the player to move
            h = zob[0, 36 + 4 * 9 + p]
            for c in range(N_CELLS):
                v = s[c]
                h ^= zob[v, c]
                if v > 0:
                    mine = (v - 1) // 2 == p
                    cat = (v - 1) % 2 == 1
                    feats[i, 10 + (0 if mine else 2) + (1 if cat else 0)] += 1
                    feats[i, 15] += 1
                    if edge[c]:
                        feats[i, 14] += 1
                    if cat:
                        feats[i, 17] += 1
                        if edge[c]:
                            feats[i, 16] += 1
            for k in range(4):
                h ^= zob[0, 36 + 9 * k + s[fast.POOL + k]]
            hashes[offsets[i] + j] = h
            feats[i, 19] += fast.legal_moves(s, buf)
            win = _winning_move(s, MAX_MOVES, buf) >= 0
            own_off, opp_off = _off_by_owner(s, tok)
            t = tok - MOVE_OFFSET
            feats[i, 0] += 1
            feats[i, 2] += own_off
            feats[i, 3] += opp_off
            feats[i, 6] += t // N_CELLS
            feats[i, 18] += edge[t % N_CELLS]
            before = s.copy()
            fast.play(s, tok, MAX_MOVES)
            feats[i, 1] += s[fast.PUSHED]
            feats[i, 4] += s[fast.GRAD_MOVER]
            feats[i, 5] += s[fast.GRAD_OPP]
            if win:
                feats[i, 7] += 1
                if s[fast.RESULT] == p:
                    feats[i, 8] += 1
            if s[fast.RESULT] == fast.ONGOING and fast._opponent_can_win(s, MAX_MOVES, reply):
                if _has_safe_move(before, buf, reply):  # an avoidable blunder
                    feats[i, 9] += 1
        result[i] = s[fast.RESULT]
        kind[i] = s[fast.WIN_KIND]
    return feats, result, kind, hashes


def describe(path: Path, n: int | None, rng):
    d = np.load(path)
    moves, length = d["moves"], d["length"].astype(np.int64)
    if n and n < len(length):
        idx = rng.choice(len(length), n, replace=False)
        moves, length = moves[idx], length[idx]
    offsets = np.concatenate([[0], np.cumsum(length)]).astype(np.int64)
    zob = np.random.default_rng(12345).integers(0, 2**63, size=(5, 36 + 4 * 9 + 2), dtype=np.int64).astype(np.uint64)
    feats, result, kind, hashes = game_features(moves, length, offsets, zob, EDGE)
    tot = feats.sum(0)
    f = lambda name: tot[F[name]]  # noqa: E731
    nm = f("moves")
    out = {}
    out["games"] = f"{len(length):,}"
    out["length: mean / median / 90th pct"] = (f"{length.mean():.1f} / {np.median(length):.0f} / "
                                              f"{np.percentile(length, 90):.0f}")
    out["first player wins"] = f"{(result == 0).mean():.1%}"
    for k in range(1, len(fast.WIN_KINDS)):
        frac = (kind == k).mean()
        if frac > 0:
            label = {"three_cats": "ends: mover makes three cats",
                     "opp_three_cats": "ends: mover boops opponent into three cats",
                     "eight_cats": "ends: eight cats", "cap": "ends: move cap (draw)"}[fast.WIN_KINDS[k]]
            out[label] = f"{frac:.1%}"
    out["legal moves per position"] = f"{f('n_legal') / nm:.1f}"
    out["cat placements (share of moves)"] = f"{f('cat_placed') / nm:.1%}"
    out["placements on an edge cell (20 of 36)"] = f"{f('placed_edge') / nm:.1%}"
    out["pieces pushed per move"] = f"{f('pushed') / nm:.2f}"
    out["own pieces pushed off per move"] = f"{f('own_off') / nm:.3f}"
    out["opponent pieces pushed off per move"] = f"{f('opp_off') / nm:.3f}"
    out["graduations per move (mover / opponent)"] = f"{f('grad_mover') / nm:.3f} / {f('grad_opp') / nm:.3f}"
    out["pieces on board per position (mine K, C / theirs K, C)"] = " / ".join(
        f"{f(x) / nm:.2f}" for x in ("own_kittens", "own_cats", "opp_kittens", "opp_cats"))
    out["pieces on edge cells"] = f"{f('pieces_edge') / max(1, f('pieces')):.1%}"
    out["cats on edge cells"] = f"{f('cats_edge') / max(1, f('cats')):.1%}"
    out["positions with a win available"] = f"{f('win_available') / nm:.1%}"
    out["... of which the win is taken"] = f"{f('win_taken') / max(1, f('win_available')):.1%}"
    out["moves handing the opponent a win when a safe move existed"] = f"{f('blunder') / nm:.1%}"
    out["distinct positions / all positions"] = f"{len(np.unique(hashes)) / len(hashes):.1%}"
    for ply in (4, 8, 16, 30):
        sel = length > ply
        h = hashes[offsets[:-1][sel] + ply]
        out[f"distinct positions at move {ply} / games reaching it"] = f"{len(np.unique(h)) / max(1, sel.sum()):.1%}"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="name=path.npz or path.npz")
    ap.add_argument("--n", type=int, default=20_000, help="games sampled from each dataset")
    ap.add_argument("--md", help="also write the table to this markdown file")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cols = {}
    for spec in a.datasets:
        name, _, path = spec.rpartition("=")
        path = Path(path)
        cols[name or path.stem] = describe(path, a.n, rng)
    rows = list(dict.fromkeys(k for c in cols.values() for k in c))
    lines = ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for r in rows:
        lines.append(f"| {r} | " + " | ".join(c.get(r, "") for c in cols.values()) + " |")
    table = "\n".join(lines)
    print(table)
    if a.md:
        Path(a.md).write_text(table + "\n")


if __name__ == "__main__":
    main()
