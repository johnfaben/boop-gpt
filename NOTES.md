# Project notes

Where things stand, for picking the project up in a fresh session.

## Goal

Two strands:

1. **The main question:** does a GPT trained only on Boop move sequences build an internal
   representation of the board (Othello-GPT style)? This follows
   [connect4-gpt](https://github.com/johnfaben/connect4-gpt), where the answer was "only partly":
   because Connect 4 pieces never move or change, the model can store each piece at the position
   where it was played and gather only the pieces it needs. A bigger model (8 layers x 512) did
   hold a fuller board (92% of filled cells at layer 2, mine/theirs), but the win check only
   needs the lines through the last piece. Boop was chosen because one move pushes up to eight
   pieces, so the current board can't be read off the move history without tracking it.
2. **A side project:** train decent Boop players, as an exercise in itself (heuristics, MCTS,
   then AlphaZero-style self-play), and possibly to generate stronger training games.

## What exists

- `RULES.md`: the exact rules, including our fixed ("lexical") tie-breaks and departures from the
  published game. Read this first.
- `boop/engine.py`: readable reference engine (pure Python, slow).
- `boop/fast.py`: Numba engine, checked move-for-move against the reference. Also the players,
  `match()` (parallel games between two players) and `generate()` (batch game generation).
  Player ids: `player_id("random" | "greedy" | "lookahead" | "mctsN" | "gmctsN")`.
- `scripts/boop_gen.py`: random games with statistics (reference engine).
- `scripts/arena.py`: round-robin tournaments with Elo, e.g.
  `.venv/Scripts/python scripts/arena.py --games 200 --players lookahead mcts400 mcts1600`
- `docs/mcts.html`: explainer for the MCTS player, with all tournament results.
- `tests/`: 16 tests (`.venv/Scripts/python -m pytest`).

## Key numbers

- Random games: median 57 moves, max seen 107; all finish (no draws in 2,000 games).
  50% end by three cats, 34% by eight cats, 16% by the mover booping the opponent into three cats.
- About 1.35 pieces pushed per move; about 33 legal moves on average (36 at the start, up to 72).
- Speed (8-core laptop): random self-play about 5.4M moves/s. 1M games: random about 11 s,
  greedy v random about 2 min, lookahead v lookahead about 3.3 h.
- Elo (random = 0, 200 games per pairing): mcts1600 1373, mcts400 870, lookahead 750,
  mcts100 398, greedy 272. mcts6400 beat lookahead 200-0 and mcts1600 182-18.
- MCTS per move on one core: 100 sims 4 ms, 400 sims 16 ms, 1600 sims 62 ms.
- Greedy rollouts cost about 20x random ones and lose badly at equal time (gmcts80, same time as
  mcts1600, scores 14% against lookahead; mcts1600 scores 98%). See `docs/mcts.html`.

## Environment

- `.venv` (gitignored) is made with `--system-site-packages` on the system Python 3.13, plus
  `numba`. PyPI connections from this machine reset intermittently: `pip install --retries 10`.
- IPv6 connections to raw.githubusercontent.com get reset on this network (IPv4 works), which
  broke `runpodctl send/receive` in the connect4 project. Use `curl -4` for downloads.
- RunPod was used for connect4 training (RTX 4090, about $0.89/hr); nothing is running there now.

## Next steps (not started)

1. **AlphaZero-style player.** Small policy + value network over the board and both pools;
   MCTS with PUCT guided by the network (replaces random rollouts); self-play with batched network
   evaluation across many games; train on search visit counts and game results; check each
   generation in the arena against mcts1600/mcts6400. Self-play is CPU-heavy (RunPod CPU pod or
   GPU pod with many vCPUs).
2. **GPT study (the main goal).** Training data: random games (legal-move prediction is what
   forces board tracking), possibly plus a second dataset from trained players sampled with
   temperature. Tokens are already defined in `RULES.md` (77-token vocabulary, sequences up to
   about 110). Pre-generate data with `fast.generate()` (store moves as uint8; the current return
   type is int64 and 200 wide, about 1.6 GB per million games). Then probes (board cells by
   piece type and mine/theirs, plus each player's pool counts), attention analysis and
   interventions, reusing the approach from connect4-gpt (`c4/probing.py`, `scripts/intervene.py`).
