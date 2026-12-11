"""Round-robin tournament between the built-in players, with Elo ratings (random = 0).

Examples:
    .venv/Scripts/python scripts/arena.py --games 2000
    .venv/Scripts/python scripts/arena.py --games 200 --players lookahead mcts1600 runs/r1/latest.pt:200

A player ending in .pt (optionally followed by :N) is an AlphaZero-style network searching N
simulations per move (default 200). Elo is anchored with the first player listed at 0.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boop import fast  # noqa: E402
from boop.engine import MAX_MOVES  # noqa: E402

def make_player(name: str):
    from boop.az.play import make_player as mp
    return mp(name) if ".pt" in name else fast.player_id(name)


def play_pair(pa, pb, games, seed):
    """Like fast.match for any two players (built-in ids or NetPlayers)."""
    if isinstance(pa, int) and isinstance(pb, int):
        return fast.match(pa, pb, games, seed, MAX_MOVES)
    from boop.az.play import match
    np.random.seed(seed)
    return match(pa, pb, games, slots=min(games, 256))


def fit_elo(names, results, iters=5000, lr=10.0):
    """Bradley-Terry fit: results[(a, b)] = (score of a, games). Anchored with names[0] = 0."""
    r = np.zeros(len(names))
    idx = {n: i for i, n in enumerate(names)}
    for _ in range(iters):
        grad = np.zeros(len(names))
        for (a, b), (score, n) in results.items():
            i, j = idx[a], idx[b]
            expected = n / (1 + 10 ** ((r[j] - r[i]) / 400))
            grad[i] += score - expected
            grad[j] -= score - expected
        r += lr * grad / max(1, sum(n for _, n in results.values())) * len(names)
        r -= r[0]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000, help="games per pairing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--players", nargs="+", default=["random", "greedy", "lookahead"],
                    help="random, greedy, lookahead, mctsN (N simulations, random rollouts), gmctsN (greedy rollouts), "
                         "or path/to/net.pt[:N] (network search, N simulations)")
    ap.add_argument("--no-speed", action="store_true", help="skip the random self-play speed check")
    a = ap.parse_args()

    ids = [make_player(n) for n in a.players]
    names = list(a.players)
    fast.match(0, 0, 2, 0, MAX_MOVES)  # compile

    results = {}
    width = max(24, 2 * max(map(len, names)) + 5)
    print(f"{'pairing':<{width}}{'A wins':>8}{'B wins':>8}{'draws':>7}{'A score':>9}{'mean len':>10}{'time':>8}")
    for (ia, na), (ib, nb) in itertools.combinations(zip(ids, names), 2):
        t0 = time.time()
        w, L, k = play_pair(ia, ib, a.games, a.seed)
        dt = time.time() - t0
        aw, bw, dr = (w == 0).sum(), (w == 1).sum(), (w == 2).sum()
        score = aw + 0.5 * dr
        results[(na, nb)] = (score, a.games)
        print(f"{na + ' v ' + nb:<{width}}{aw:>8}{bw:>8}{dr:>7}{score / a.games:>9.3f}{L.mean():>10.1f}{dt:>7.1f}s")
        kinds = np.bincount(k, minlength=len(fast.WIN_KINDS))
        print(" " * 4 + "  ".join(f"{fast.WIN_KINDS[i]} {kinds[i]}" for i in range(1, len(kinds)) if kinds[i]), flush=True)

    elo = fit_elo(names, results)
    print(f"\nElo ({names[0]} = 0):")
    for n, e in sorted(zip(names, elo), key=lambda x: -x[1]):
        print(f"  {n:<{max(10, max(map(len, names)))}} {e:7.0f}")

    if a.no_speed:
        return
    # speed: random self-play
    t0 = time.time()
    _, L, _ = fast.match(fast.RANDOM, fast.RANDOM, 20_000, 1, MAX_MOVES)
    dt = time.time() - t0
    print(f"\nrandom self-play: 20,000 games in {dt:.2f}s ({L.sum() / dt:,.0f} moves/s, all cores)")


if __name__ == "__main__":
    main()
