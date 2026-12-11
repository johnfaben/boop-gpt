# Random games v games from the trained player

What do games from the AlphaZero-style player (`models/az_smoke_g20.pt`, see NOTES.md) contain
that random games don't? 20,000 games from each dataset, every position measured by
`scripts/compare_games.py`:

```
.venv/Scripts/python scripts/compare_games.py random=data/random_1m.npz lookahead=data/lookahead_20k.npz \
    "policy T=1=data/az_t1_20k.npz" "policy T=0.5=data/az_t05_1m.npz" \
    "policy T=0.25=data/az_t025_20k.npz" "16 sims T=1=data/az_s16_t1_20k.npz" --n 20000
```

The datasets (made with `scripts/az_generate.py`; `data/` is not in git):

- **random**: uniformly random moves (1M games, 14 s).
- **lookahead**: the heuristic player on both sides (wins if it can, never hands the opponent an
  immediate win, otherwise prefers graduating). 20k games.
- **policy T**: the network's policy on both sides, every move sampled from policy^(1/T), one
  network evaluation per move (about 650 games/s); immediate wins always taken. T=0.5 is the
  1M-game training set; T=1 and T=0.25 are 20k each.
- **16 sims T=1**: a 16-simulation search per move, moves sampled in proportion to visits
  (48 games/s). 20k games.

How strong the generators are (score over 200 games against each built-in player):

| generator | lookahead | mcts400 | mcts1600 |
|---|---|---|---|
| policy T=1 | 0.62 | 0.74 | 0.30 |
| policy T=0.5 | 0.80 | 0.95 | 0.66 |
| policy T=0.25 | 0.88 | 0.98 | 0.78 |
| 16 sims T=1 | 0.91 | 0.98 | 0.84 |

(The network with a 100-simulation search and no sampling beats mcts1600 99-1.)

| | random | lookahead | policy T=1 | policy T=0.5 | policy T=0.25 | 16 sims T=1 |
|---|---|---|---|---|---|---|
| games | 20,000 | 20,000 | 20,000 | 20,000 | 20,000 | 20,000 |
| length: mean / median / 90th pct | 58.2 / 57 / 74 | 64.8 / 64 / 80 | 36.4 / 36 / 49 | 33.0 / 33 / 45 | 30.9 / 31 / 42 | 35.6 / 35 / 48 |
| first player wins | 51.4% | 51.6% | 52.4% | 50.1% | 44.7% | 50.0% |
| ends: mover makes three cats | 51.1% | 68.6% | 99.1% | 99.3% | 99.4% | 98.8% |
| ends: mover boops opponent into three cats | 14.0% |  | 0.6% | 0.5% | 0.4% | 0.6% |
| ends: eight cats | 34.9% | 31.3% | 0.2% | 0.2% | 0.2% | 0.6% |
| ends: move cap (draw) |  | 0.0% |  |  | 0.0% |  |
| legal moves per position | 33.0 | 38.6 | 39.1 | 40.2 | 40.9 | 40.3 |
| cat placements (share of moves) | 37.3% | 58.7% | 28.8% | 31.3% | 32.9% | 33.4% |
| placements on an edge cell (20 of 36) | 53.8% | 50.1% | 17.9% | 8.7% | 7.4% | 7.4% |
| pieces pushed per move | 1.36 | 1.11 | 1.53 | 1.59 | 1.55 | 1.64 |
| own pieces pushed off per move | 0.237 | 0.173 | 0.071 | 0.039 | 0.028 | 0.039 |
| opponent pieces pushed off per move | 0.257 | 0.239 | 0.346 | 0.329 | 0.305 | 0.340 |
| graduations per move (mover / opponent) | 0.059 / 0.020 | 0.136 / 0.000 | 0.092 / 0.007 | 0.105 / 0.005 | 0.112 / 0.005 | 0.105 / 0.005 |
| pieces on board per position (mine K, C / theirs K, C) | 2.88 / 1.59 / 3.20 / 1.73 | 1.33 / 2.00 / 1.42 / 2.22 | 2.34 / 0.89 / 2.74 / 1.00 | 2.14 / 0.91 / 2.50 / 1.04 | 1.99 / 0.93 / 2.32 / 1.06 | 2.15 / 1.01 / 2.50 / 1.16 |
| pieces on edge cells | 59.9% | 62.7% | 53.0% | 52.9% | 52.5% | 53.6% |
| cats on edge cells | 57.9% | 59.6% | 42.7% | 43.1% | 43.0% | 45.6% |
| positions with a win available | 10.5% | 1.5% | 2.7% | 3.0% | 3.2% | 2.8% |
| ... of which the win is taken | 14.1% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| moves handing the opponent a win when a safe move existed | 9.3% | 0.0% | 2.4% | 2.7% | 2.8% | 2.4% |
| distinct positions / all positions | 93.7% | 94.1% | 84.8% | 68.7% | 38.1% | 66.0% |
| distinct positions at move 4 / games reaching it | 90.7% | 90.4% | 33.4% | 4.1% | 0.4% | 0.4% |
| distinct positions at move 8 / games reaching it | 100.0% | 99.7% | 96.2% | 32.6% | 3.0% | 13.1% |
| distinct positions at move 16 / games reaching it | 100.0% | 100.0% | 100.0% | 96.1% | 31.5% | 91.0% |
| distinct positions at move 30 / games reaching it | 100.0% | 100.0% | 100.0% | 100.0% | 93.9% | 100.0% |

"Mine"/"theirs" and "own"/"opponent" are from the point of view of the player to move. "Win
available": the player to move has a move that wins at once. The network players always take
it, as does lookahead (random takes it 14% of the time).

## What is different in the trained player's games

- **How games end.** Random games end three ways: three cats (51%), eight cats (35%), or the mover
  booping the opponent into three cats (14%). Good games almost all end with three cats (99%);
  the eight-cats win practically disappears (0.2%). Lookahead, which loves graduating, still gets
  31% eight-cats wins.
- **Shorter games**: 33 moves (T=0.5) against 58 random. Fewer pieces on the board at any time,
  and so more legal moves per position (40 against 33).
- **Booping as a weapon.** Random moves push both players' pieces off the board equally often
  (0.24 own, 0.26 opponent's per move). The network pushes the opponent's pieces off 8x as often
  as its own (0.33 against 0.04).
- **Placement.** Random play puts 54% of pieces on edge cells (20 of the 36 cells are edge cells).
  The network places on an edge only 9% of the time (T=0.5); pieces still end up on the edge
  about half the time, because they get pushed there. Its cats sit on the edge less (43% v 58%).
- **Graduations**: about 1 move in 10 graduates a line of the mover's (0.105, against 0.059
  random), and the mover rarely graduates a line for the opponent (0.005 against 0.020).
- **Tactics**: random play hands the opponent an immediate win 9.3% of the time when it had a
  safe move; policy sampling at T=0.5 does it 2.7% of the time, and wins on offer are always
  taken.
- **Less variety, mostly in the opening.** At T=0.5, the 20,000 games share only 4% distinct
  positions after 4 moves and 33% after 8, but by move 16 almost every game is unique (96%). Over
  all positions, 69% are distinct (random: 94%). Lower temperature or a search collapses the
  openings much further (16 sims: 0.4% distinct after 4 moves); T=1 keeps more variety but plays
  noticeably worse.

## For the GPT study

- Good games have structure random games lack (purposeful pushes, central placement, deliberate
  graduation, near-wins and their defence). A GPT trained on them could use strategy as well as
  the rules to predict moves, so it may need less of a board model, or a different one: worth
  probing for things like "a win is available" or "this line is about to graduate" as well as the
  board.
- They also cover a narrower part of the game: few eight-cat positions, few late positions with
  many cats, repeated openings. A model trained only on them may track the board less well in
  unusual positions; testing each model on the other dataset's games would show this.
- Tokens per game differ (33 against 58 moves), so equal numbers of games are not equal amounts of
  training data.
- If opening variety matters, generate with `--open-random 2` to `4` (a few uniformly random
  opening moves) or at T=1.
