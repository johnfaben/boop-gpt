"""Play uniformly random Boop games and report statistics (optionally save token sequences).

Example:
    .venv/Scripts/python scripts/boop_gen.py --games 2000 --max-moves 2000
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boop.engine import BOS, PAD, end_token, random_game  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--max-moves", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None, help="write tokens to this .npz")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    stats = {"pushed": [], "off_board": [], "graduations": [], "n_legal": []}
    games, lengths, kinds, results = [], [], Counter(), Counter()
    t0 = time.time()
    for _ in range(a.games):
        moves, result, kind = random_game(rng, a.max_moves, stats)
        games.append(moves + [end_token(moves, result)])
        lengths.append(len(moves))
        kinds[kind] += 1
        results[result] += 1
    dt = time.time() - t0
    L = np.array(lengths)

    print(f"{a.games} games in {dt:.1f}s ({1000 * dt / a.games:.1f} ms/game, {L.sum() / dt:,.0f} moves/s)")
    print(f"\ngame length (moves): mean {L.mean():.1f}  median {np.median(L):.0f}  "
          f"p10 {np.percentile(L, 10):.0f}  p90 {np.percentile(L, 90):.0f}  p99 {np.percentile(L, 99):.0f}  max {L.max()}")
    edges = [0, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1000, 10 ** 9]
    hist = np.histogram(L, bins=edges)[0]
    for lo, hi, n in zip(edges[:-1], edges[1:], hist):
        if n:
            print(f"  {lo:>4}-{hi - 1 if hi < 10 ** 9 else '':<5} {n:>6}  {100 * n / a.games:5.1f}%")
    print("\nhow games ended:")
    for k, n in kinds.most_common():
        print(f"  {k:<16} {n:>6}  {100 * n / a.games:5.1f}%")
    print(f"  first player won {results[0]}, second {results[1]}, draws (cap) {results[2]}")

    pushed = np.array(stats["pushed"])
    print("\nper move:")
    print(f"  pieces pushed        mean {pushed.mean():.2f}  (0: {100 * (pushed == 0).mean():.0f}%, "
          f">=2: {100 * (pushed >= 2).mean():.0f}%, max {pushed.max()})")
    print(f"  pushed off the board mean {np.mean(stats['off_board']):.2f}")
    print(f"  lines graduated      mean {np.mean(stats['graduations']):.3f}  "
          f"(per game {np.sum(stats['graduations']) / a.games:.1f})")
    print(f"  legal moves          mean {np.mean(stats['n_legal']):.1f}")

    if a.save:
        T = max(len(g) for g in games) + 1
        tokens = np.full((len(games), T), PAD, dtype=np.uint8)
        for i, g in enumerate(games):
            tokens[i, 0] = BOS
            tokens[i, 1:1 + len(g)] = g
        a.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save, tokens=tokens, lengths=L)
        print(f"\nsaved {tokens.shape} to {a.save}")


if __name__ == "__main__":
    main()
