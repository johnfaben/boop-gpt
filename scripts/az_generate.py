"""Generate Boop games with a trained network on both sides, for GPT training data.

Moves are sampled (temperature) so the games are varied; immediate wins are always taken.
--sims 1 (the default) plays straight from the network's policy, one evaluation per move, which
is fast (hundreds of games a second on a laptop); more simulations play better but slower.

Output: an .npz with moves (n, max_len) uint8 move tokens (see RULES.md) padded with PAD = 0,
length, result (winner 0/1, or 2 = draw) and kind (fast.WIN_KINDS index), plus a .json alongside
with the settings. Built-in players can be used too (--player lookahead, --player random).

Example:
    .venv/Scripts/python scripts/az_generate.py --net models/az_smoke_g20.pt --games 100000 \\
        --out data/az_policy_t1.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boop import fast  # noqa: E402
from boop.az import net as aznet  # noqa: E402
from boop.az.play import SearchParams, generate_games  # noqa: E402
from boop.engine import MAX_MOVES  # noqa: E402


def generate_builtin(player: str, n: int, seed: int, chunk: int = 100_000):
    pid = fast.player_id(player)
    parts = []
    for i in range(0, n, chunk):
        m, L, r = fast.generate(pid, pid, min(chunk, n - i), seed + i, MAX_MOVES)
        parts.append((np.where(m < 0, 0, m).astype(np.uint8), L, r))
    moves = np.concatenate([p[0] for p in parts])
    length = np.concatenate([p[1] for p in parts])
    result = np.concatenate([p[2] for p in parts])
    kind = np.full(n, -1)  # fast.generate does not return the win kind
    return moves, length, result, kind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", help="network checkpoint (.pt)")
    ap.add_argument("--player", help="instead of --net: a built-in player (random, greedy, lookahead, ...)")
    ap.add_argument("--games", type=int, default=100_000)
    ap.add_argument("--sims", type=int, default=1, help="simulations per move (1 = straight from the policy)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--temp-moves", type=int, default=MAX_MOVES, help="sample moves before this; then best move")
    ap.add_argument("--open-random", type=int, default=0, help="uniformly random opening moves")
    ap.add_argument("--slots", type=int, default=1024, help="games played side by side")
    ap.add_argument("--chunk", type=int, default=20_000, help="games per batch (progress is printed per batch)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="used for built-in players; network games are not seeded")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    t0 = time.time()
    if a.player:
        moves, length, result, kind = generate_builtin(a.player, a.games, a.seed)
    else:
        net = aznet.load(a.net)
        sp = SearchParams(temp_moves=a.temp_moves, temperature=a.temperature, open_random=a.open_random)
        parts = []
        for i in range(0, a.games, a.chunk):
            n = min(a.chunk, a.games - i)
            parts.append(generate_games(net, n, a.sims, sp, slots=a.slots))
            done = i + n
            print(f"  {done:,} games, {time.time() - t0:.0f}s ({done / (time.time() - t0):.0f} games/s)", flush=True)
        moves, length, result, kind = (np.concatenate(x) for x in zip(*parts))
    dt = time.time() - t0
    max_len = int(length.max())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, moves=moves[:, :max_len], length=length.astype(np.int16),
                        result=result.astype(np.int8), kind=kind.astype(np.int8))
    meta = {k: v for k, v in vars(a).items() if k not in ("out", "chunk", "threads", "slots")}
    meta.update(seconds=round(dt, 1), mean_len=round(float(length.mean()), 2), max_len=max_len)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"{a.games:,} games in {dt:.0f}s ({a.games / dt:.0f} games/s), mean length {length.mean():.1f}, "
          f"max {max_len} -> {out}")


if __name__ == "__main__":
    main()
