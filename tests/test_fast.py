import numpy as np

from boop import fast
from boop.engine import MAX_MOVES, ONGOING, Game


def test_fast_engine_matches_reference():
    """Play random games on the readable engine and the Numba one, comparing after every move."""
    rng = np.random.default_rng(1)
    buf = np.empty(72, dtype=np.int64)
    kinds = {"": 0, "three_cats": 1, "opp_three_cats": 2, "eight_cats": 3, "cap": 4}
    for _ in range(300):
        g, s = Game(), fast.new_state()
        while g.result == ONGOING:
            legal = g.legal_moves()
            n = fast.legal_moves(s, buf)
            assert buf[:n].tolist() == legal
            tok = legal[rng.integers(len(legal))]
            g.play(tok)
            fast.play(s, tok, MAX_MOVES)
            assert s[:36].tolist() == g.board.tolist()
            assert s[36:40].tolist() == g.pool.reshape(-1).tolist()
            assert s[fast.RESULT] == g.result
            if g.result == ONGOING:
                assert s[fast.TO_MOVE] == g.to_move
        assert s[fast.WIN_KIND] == kinds[g.win_kind]


def test_players_and_match_run():
    for pa, pb in ((fast.RANDOM, fast.GREEDY), (fast.LOOKAHEAD, fast.RANDOM)):
        winner, length, kind = fast.match(pa, pb, 20, 0, MAX_MOVES)
        assert set(winner.tolist()) <= {0, 1, 2}
        assert (length > 0).all() and (length <= MAX_MOVES).all()


def test_generate_is_deterministic_and_legal():
    m1, l1, r1 = fast.generate(fast.GREEDY, fast.RANDOM, 10, 5, MAX_MOVES)
    m2, l2, r2 = fast.generate(fast.GREEDY, fast.RANDOM, 10, 5, MAX_MOVES)
    assert (m1 == m2).all() and (l1 == l2).all()
    for moves, L, res in zip(m1, l1, r1):  # replay on the reference engine
        g = Game()
        for tok in moves[:L]:
            assert int(tok) in g.legal_moves()
            g.play(int(tok))
        assert g.result == res


def test_mcts_takes_immediate_win():
    # player 0 has cats at 30, 31 and a cat in the pool: placing at 32 wins
    s = fast.new_state()
    s[30] = s[31] = 2
    s[36:40] = [5, 1, 8, 0]
    s[13] = 3  # an opponent kitten somewhere harmless
    s[38] = 7
    assert fast.choose(s, fast.mcts_player(200), MAX_MOVES) == 2 + 36 + 32  # cat at 32


def test_mcts_beats_random():
    winner, _, _ = fast.match(fast.mcts_player(100), fast.RANDOM, 20, 0, MAX_MOVES)
    assert (winner == 0).mean() >= 0.9


def test_player_names_round_trip():
    for name in ("random", "greedy", "lookahead", "mcts400", "gmcts80"):
        assert fast.player_name(fast.player_id(name)) == name


def test_greedy_rollout_mcts_beats_greedy():
    winner, _, _ = fast.match(fast.player_id("gmcts200"), fast.GREEDY, 20, 0, MAX_MOVES)
    assert (winner == 0).mean() >= 0.8
