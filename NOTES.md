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
- `boop/az/`: AlphaZero-style player (see below). `scripts/az_train.py`: its training loop.
  `models/az_smoke_g20.pt`: the trained network.
- `scripts/az_generate.py`: game datasets from the network (or a built-in player).
  `scripts/compare_games.py`: compares datasets; results in `docs/game_comparison.md`.
- `web/`: play against the agents in a browser. `.venv/Scripts/python web/server.py` (port 8000;
  `--model path.pt` adds a network; `models/*.pt` are always listed). Standard-library server, no
  game state on the server: the page sends the move list each time. Each move comes back with a
  trace (placement, pushes, graduations, automatic graduation) that the page animates; the trace
  is checked against the fast engine. The game is kept in the URL hash. Network search runs one
  position at a time on a single worker thread with torch and Numba each set to 1 thread (about
  3x faster than the defaults for batch size 1): 1600 simulations take 2-4 s a move.
- `tests/`: 26 tests (`.venv/Scripts/python -m pytest`), 6 of them for `boop/az`, 4 for `web/`.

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

## AlphaZero-style player (branch `alphazero`)

- **Network** (`boop/az/net.py`): ResNet on 9 planes from the side to move (my/their kittens and
  cats, the four pool counts as constant planes, a plane of ones). Policy: a 1x1 conv to 2 planes
  = 72 logits indexed like move tokens - 2. Value: tanh. Default 4 blocks x 32 channels (82k
  parameters). For inference it is traced and run through `torch.jit.optimize_for_inference`
  (BatchNorm folded in), about 30% faster on this CPU.
- **Search** (`boop/az/search.py`, Numba): PUCT, c_puct 1.5, first-play urgency = parent value
  - 0.2, Dirichlet noise (0.3, 25%) at the root in self-play. Many games run side by side, one
  tree per slot: `select_step` (parallel over slots) walks each tree to a leaf and encodes it,
  the network evaluates all pending leaves in one batch, `expand_step` adds children and backs up.
  Immediate wins are always played without search. Built-in players can occupy either side, so
  the same code plays self-play games, matches and arena games.
- **Self-play** (`boop/az/play.py`, `scripts/az_train.py`): playout cap randomization (KataGo):
  25% of moves get a full 160-simulation search and are recorded as training positions; the rest
  get 32 simulations and are not recorded. First 12 moves sampled in proportion to visits. Each
  generation: 512 games, then AdamW (lr 1e-3, wd 1e-4) on positions from a window of the most
  recent 50k-500k, each position used about 4 times. Policy loss is cross-entropy to the visit
  distribution (illegal moves masked), value loss MSE to the game result.
- **No symmetry augmentation**: the lexical tie-breaks (which line graduates, which kitten
  auto-graduates) mean rotated/reflected positions are not exactly equivalent. Could be tried.
- **Speed on this laptop** (4 cores): about 20k network evaluations/s with 4x32, about 7 games/s
  in self-play, about 75 s per generation including training. The network is about 90% of the
  time; the tree code about 7%. Torch threads 4 is better than 8. 6x64 is about 5x slower.
- Runs are in `runs/<name>/` (gitignored): `log.csv`, `eval.csv`, `gen_NNNN.pt`, `latest.pt`
  (with optimizer state), `buffer.npz`. Rerunning with the same `--run` resumes.
- Arena: `scripts/arena.py --players mcts1600 runs/<name>/latest.pt:200` (network players are
  `path.pt[:sims]`).
- **Result (run `smoke`, 4x32, default settings, 32 min, 20 generations, ~10k games):** with
  100 simulations per move, score over 100 games v lookahead / mcts400 / mcts1600:
  gen 5 (7 min) 0.97 / 0.96 / 0.71; gen 10 0.99 / 1.00 / 0.90; gen 15 1.00 / 1.00 / 0.99;
  gen 20 1.00 / 1.00 / 0.99. Policy loss still falling (3.40 -> 2.28) when stopped.
- **Decision (2026-12-10): stop here.** The aim is a player that generates interesting games for
  the GPT study, not the strongest possible player, so no overnight run or RunPod. gen 20 of
  `smoke` is the player (copied to `models/az_smoke_g20.pt`). Not measured: strength against
  mcts6400.

## Datasets (in `data/`, gitignored; regenerate with `scripts/az_generate.py`)

Format: `.npz` with `moves` (n, max_len) uint8 move tokens (RULES.md) padded with PAD = 0,
`length` int16, `result` int8 (winner, 2 = draw), `kind` int8 (WIN_KINDS index; -1 for built-in
players, whose generator doesn't return it), and a `.json` of the settings alongside.

- `random_1m.npz`: 1M random games (14 s). Mean length 58.
- `az_t05_1m.npz`: 1M games, network policy on both sides sampled at temperature 0.5, one
  evaluation per move, immediate wins always taken (26 min at about 650 games/s). Mean length 33.
  Beats lookahead 0.80, mcts400 0.95, mcts1600 0.66.
- 20k-game comparison sets: `az_t1_20k`, `az_t025_20k`, `az_s16_t1_20k` (16-simulation search),
  `lookahead_20k`.

What the network's games have that random ones don't (full table in `docs/game_comparison.md`):
99% end by three cats (random: 51%, with 35% eight cats and 14% booping the opponent into three
cats); 33 moves not 58; it pushes the opponent's pieces off 8x as often as its own (random: equal);
places on an edge cell 9% of the time (random 54%); graduates more and rarely graduates the
opponent; never misses an immediate win and hands one over 2.7% of the time (random 9.3%).
Variety: openings repeat a lot at T=0.5 (4% distinct positions after 4 moves, 33% after 8) but
games are almost all unique by move 16. Use `--open-random` or T=1 for more opening variety.

## Next steps

1. **GPT study (the main goal).** Training data: random games (legal-move prediction is what
   forces board tracking) and/or the trained player's games (`data/`, above). Training on each
   and testing on the other is a question in itself: does skilled play change the board model?
   Tokens are already defined in `RULES.md` (77-token vocabulary; the longest of 1M random games
   is 132 moves, of 1M network games 123). Data is pre-generated as uint8 (above);
   `fast.generate()` itself still returns int64, 200 wide, so `az_generate.py` converts it in
   chunks. Then probes (board cells by piece type and mine/theirs, plus each player's pool
   counts), attention analysis and interventions, reusing the approach from connect4-gpt (`c4/probing.py`, `scripts/intervene.py`).
