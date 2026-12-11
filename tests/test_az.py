import numpy as np
import torch

from boop import fast
from boop.az import search
from boop.az.net import BoopNet
from boop.az.play import NetPlayer, SearchParams, choose_moves, generate_games, match, self_play
from boop.engine import MAX_MOVES, MOVE_OFFSET, ONGOING, Game


class UniformNet(torch.nn.Module):
    """Equal priors on every move and value 0: search is guided by game results only."""

    def forward(self, x):
        return torch.zeros(x.shape[0], 72), torch.zeros(x.shape[0])


def random_positions(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    buf = np.empty(72, np.int64)
    while len(out) < n:
        s = fast.new_state()
        while s[fast.RESULT] == ONGOING and len(out) < n:
            out.append(s.copy())
            k = fast.legal_moves(s, buf)
            fast.play(s, buf[rng.integers(k)], MAX_MOVES)
    return out


def test_encode_and_mask():
    buf = np.empty(72, np.int64)
    x = np.zeros((9, 36), np.float32)
    m = np.zeros(72, np.bool_)
    for s in random_positions(500):
        p = s[fast.TO_MOVE]
        search.encode(s, x)
        search.legal_mask(s, m)
        # same result from the stored (int8) form
        x2, m2 = np.zeros_like(x), np.zeros_like(m)
        search.encode(s[:41].astype(np.int8), x2)
        search.legal_mask(s[:41].astype(np.int8), m2)
        assert (x == x2).all() and (m == m2).all()
        for c in range(36):
            v = s[c]
            expect = np.zeros(4)
            if v:
                who, kind = (v - 1) // 2, (v - 1) % 2
                expect[(0 if who == p else 2) + kind] = 1
            assert (x[:4, c] == expect).all()
        pools = s[36:40].reshape(2, 2)
        assert np.allclose(x[4:8, 0], np.concatenate([pools[p], pools[1 - p]]) / 8)
        assert (x[8] == 1).all()
        k = fast.legal_moves(s, buf)
        assert sorted(np.flatnonzero(m)) == sorted(buf[:k] - MOVE_OFFSET)


def test_self_play_games_and_samples():
    torch.manual_seed(0)
    sp = SearchParams(temp_moves=8, sims_fast=4, p_full=0.5)
    d = self_play(BoopNet(blocks=1, channels=8), n_games=12, sims=16, sp=sp, slots=5)
    # every game replays legally on the reference engine with the same result
    for moves, L, res in zip(d["moves"], d["length"], d["result"]):
        g = Game()
        for tok in moves[:L]:
            assert int(tok) in g.legal_moves()
            g.play(int(tok))
        assert g.result == res
        assert (moves[L:] == -1).all()
    recs, pis, zs = d["recs"], d["pis"], d["zs"]
    assert len(recs) == len(pis) == len(zs) > 0
    assert len(recs) < d["length"].sum()  # fast searches are not recorded
    assert np.allclose(pis.sum(1), 1, atol=1e-5)
    m = np.zeros((len(recs), 72), np.bool_)
    search.encode_batch(recs, np.zeros((len(recs), 9, 36), np.float32), m)
    assert not (pis[~m] > 0).any()  # targets only on legal moves
    assert set(np.unique(zs)) <= {-1.0, 0.0, 1.0}


def test_value_targets_have_the_right_sign():
    d = self_play(UniformNet(), n_games=6, sims=8, sp=SearchParams(), slots=3)
    # p_full = 1, so every position is recorded: replay each game and compare
    for i, (moves, L, res) in enumerate(zip(d["moves"], d["length"], d["result"])):
        recs, zs = d["recs"][d["game"] == i], d["zs"][d["game"] == i]
        assert len(recs) == L
        s = fast.new_state()
        for j, tok in enumerate(moves[:L]):
            assert (recs[j] == s[:41]).all()
            assert zs[j] == (1 if s[fast.TO_MOVE] == res else -1)
            fast.play(s, tok, MAX_MOVES)


def test_search_avoids_giving_away_an_immediate_win():
    """With flat priors and value 0, a big enough search still sees one move ahead for the opponent:
    in positions where some moves let the opponent win at once, it should pick a safe move."""
    buf, reply = np.empty(72, np.int64), np.empty(72, np.int64)
    positions, safe_sets = [], []
    for s in random_positions(3000, seed=3):
        if search._winning_move(s, MAX_MOVES, buf) >= 0:
            continue
        n = fast.legal_moves(s, buf)
        safe = set()
        for tok in buf[:n]:
            s2 = s.copy()
            fast.play(s2, tok, MAX_MOVES)
            if s2[fast.RESULT] == ONGOING and not fast._opponent_can_win(s2, MAX_MOVES, reply):
                safe.add(int(tok))
        if 0 < len(safe) < n // 2:
            positions.append(s)
            safe_sets.append(safe)
        if len(positions) == 20:
            break
    assert len(positions) == 20
    chosen = choose_moves(UniformNet(), positions, 3000, SearchParams(fpu_red=0.0))
    assert np.mean([int(c) in safe for c, safe in zip(chosen, safe_sets)]) >= 0.9


def test_match_alternates_and_handles_two_nets():
    torch.manual_seed(1)
    a, b = NetPlayer(BoopNet(1, 8), 8), NetPlayer(UniformNet(), 8)
    winner, length, kind = match(a, b, 8, SearchParams(open_random=2), slots=4)
    assert set(winner.tolist()) <= {0, 1, 2}
    assert (length > 0).all()


def test_generate_games_are_legal_and_take_wins():
    torch.manual_seed(2)
    for sims, temp in ((1, 1.0), (1, 0.3), (4, 1.0)):
        moves, length, result, kind = generate_games(
            BoopNet(1, 8), 10, sims, SearchParams(temp_moves=MAX_MOVES, temperature=temp), slots=4)
        assert moves.dtype == np.uint8
        for m, L, res in zip(moves, length, result):
            g = Game()
            for tok in m[:L]:
                legal = g.legal_moves()
                assert int(tok) in legal
                wins = []
                for w in legal:
                    g2 = g.copy()
                    g2.play(w)
                    if g2.result == g.to_move:
                        wins.append(w)
                assert not wins or int(tok) in wins  # an available win is always taken
                g.play(int(tok))
            assert g.result == res
            assert (m[L:] == 0).all()
