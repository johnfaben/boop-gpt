# boop-gpt

Does a transformer trained only on sequences of Boop moves build an internal model of the board?

This is a follow-on to [connect4-gpt](https://github.com/johnfaben/connect4-gpt), in the spirit of
Othello-GPT. Connect 4 turned out to be too easy to solve without a board: pieces never move, so
the model can store each piece where it was played. In Boop, placing a piece pushes up to eight
neighbours, so the board has to be tracked.

- `NOTES.md`: where the project stands and what comes next
- `RULES.md`: the exact rules used, including fixed tie-breaks
- `boop/engine.py`: readable reference engine
- `boop/fast.py`: Numba engine (checked move-for-move against the reference), heuristic and MCTS players, matches and batch game generation
- `scripts/boop_gen.py`: random games and statistics
- `docs/mcts.html`: how the MCTS player works, with tournament results
- `scripts/arena.py`: round-robin tournament between players (built-in or trained networks), with Elo ratings
- `boop/az/`: AlphaZero-style player: network (`net.py`), batched PUCT search in Numba (`search.py`), self-play and match driver (`play.py`)
- `scripts/az_train.py`: self-play training loop (resumable; writes to `runs/<name>/`)
- `models/az_smoke_g20.pt`: the trained network (4 blocks x 32 channels)
- `scripts/az_generate.py`: game datasets from the trained network (or a built-in player), stored as uint8 tokens
- `scripts/compare_games.py`: compares datasets of games (how they end, pushes, graduations, blunders, diversity)
- `web/`: a local web app for playing against any of the agents: `.venv/Scripts/python web/server.py`, then open http://127.0.0.1:8000
- `tests/`: engine tests (`python -m pytest`)
