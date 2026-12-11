"""Driver for the batched search: self-play games for training, and matches between players.

A player is either a built-in player id from boop.fast (random, lookahead, mctsN, ...) or a
NetPlayer (a network plus a number of simulations per move).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..engine import MAX_MOVES, N_CELLS
from ..fast import DRAW_RESULT, N_MOVES, RESULT, STATE_LEN, TO_MOVE, WIN_KIND, new_state
from . import search
from .net import inference_net
from .search import N_ACTIONS, N_PLANES, REC_LEN


@dataclass
class NetPlayer:
    net: torch.nn.Module
    sims: int
    name: str = "az"


@dataclass
class SearchParams:
    c_puct: float = 1.5
    fpu_red: float = 0.2
    alpha: float = 0.3      # Dirichlet noise at the root (self-play only)
    eps: float = 0.25
    temp_moves: int = 0     # moves before this are sampled in proportion to visits ** (1 / temperature)
    temperature: float = 1.0
    open_random: int = 0    # this many uniformly random opening moves
    sims_fast: int = 0      # playout cap randomization: cheap search size ...
    p_full: float = 1.0     # ... and the probability of a full search instead


DEFAULT_SIMS = 200


def make_player(name: str, default_sims: int = DEFAULT_SIMS):
    """A built-in player id (random, greedy, lookahead, mctsN, gmctsN), or a NetPlayer for
    "path/to/net.pt[:sims]" (a network searching sims simulations per move)."""
    from ..fast import player_id
    from .net import load
    head, _, tail = name.rpartition(":")
    path, sims = (head, int(tail)) if tail.isdigit() and head.endswith(".pt") else (name, default_sims)
    if not path.endswith(".pt"):
        return player_id(name)
    return NetPlayer(load(path), sims, name)


def evaluate(net, X: np.ndarray):
    """Policy logits (n, 72) and values (n,) for planes X (n, 9, 36), as float32 numpy arrays."""
    with torch.inference_mode():
        logits, v = net(torch.from_numpy(X).view(-1, N_PLANES, 6, 6))
    return logits.numpy(), v.numpy()


class Slots:
    """Arrays for G games played side by side, with one search tree each."""

    def __init__(self, G: int, max_sims: int, cap: int = MAX_MOVES):
        M = 1 + (max_sims + 1) * N_ACTIONS
        self.G, self.cap = G, cap
        self.root = np.zeros((G, STATE_LEN), np.int64)
        self.move_limit = np.full(G, cap, np.int64)
        self.moves = np.full((G, cap), -1, np.int64)
        self.side_pid = np.full((G, 2), -1, np.int64)
        self.side_net = np.zeros((G, 2), np.int64)
        self.side_sims = np.ones((G, 2), np.int64)
        self.t_move = np.empty((G, M), np.int32)
        self.t_prior = np.empty((G, M), np.float32)
        self.t_N = np.empty((G, M), np.float32)
        self.t_W = np.empty((G, M), np.float32)
        self.t_first = np.empty((G, M), np.int32)
        self.t_nkids = np.empty((G, M), np.int16)
        self.t_mover = np.empty((G, M), np.int8)
        self.n_nodes = np.zeros(G, np.int64)
        self.sims_done = np.zeros(G, np.int64)
        self.sims_target = np.zeros(G, np.int64)
        self.is_full = np.zeros(G, np.bool_)
        self.path = np.zeros((G, cap + 2), np.int64)
        self.path_len = np.zeros(G, np.int64)
        self.leaf = np.zeros((G, STATE_LEN), np.int64)
        self.pending = np.zeros(G, np.bool_)
        self.over = np.ones(G, np.bool_)
        self.X = np.zeros((G, N_PLANES, N_CELLS), np.float32)
        self.logits = np.zeros((G, N_ACTIONS), np.float32)
        self.values = np.zeros(G, np.float32)
        self.smp_rec = np.zeros((G, cap, REC_LEN), np.int8)
        self.smp_pi = np.zeros((G, cap, N_ACTIONS), np.float32)
        self.n_smp = np.zeros(G, np.int64)

    def start(self, g: int) -> None:
        self.root[g] = new_state()
        self.move_limit[g] = self.cap
        self.moves[g] = -1
        self.over[g] = False
        self.n_nodes[g] = 0
        self.n_smp[g] = 0

    def run(self, nets, n_games: int, setup, finish, sp: SearchParams, record=False, noise=False):
        """Play n_games. setup(g, i) configures slot g for game i (side_pid / side_net /
        side_sims, and optionally a starting position in root[g] and a move_limit[g]);
        finish(g, i) is called when game i, in slot g, is over."""
        game_of = np.full(self.G, -1, np.int64)
        nxt = 0
        for g in range(self.G):
            if nxt < n_games:
                self.start(g)
                setup(g, nxt)
                game_of[g] = nxt
                nxt += 1
            else:
                self.over[g] = True
        while (game_of >= 0).any():
            search.select_step(
                self.root, self.move_limit, self.moves, self.side_pid, self.side_sims, sp.sims_fast, sp.p_full, record,
                sp.open_random, sp.temp_moves, sp.temperature, sp.c_puct, sp.fpu_red, self.cap,
                self.t_move, self.t_prior, self.t_N, self.t_W, self.t_first, self.t_nkids, self.t_mover,
                self.n_nodes, self.sims_done, self.sims_target, self.is_full, self.path, self.path_len,
                self.leaf, self.pending, self.over, self.X, self.smp_rec, self.smp_pi, self.n_smp)
            if self.pending.any():
                # leaves are evaluated by the network of the player searching at the root
                net_of = self.side_net[np.arange(self.G), self.root[:, TO_MOVE]]
                for i, net in enumerate(nets):
                    idx = np.flatnonzero(self.pending & (net_of == i))
                    if idx.size:
                        lg, v = evaluate(net, self.X[idx])
                        self.logits[idx] = lg
                        self.values[idx] = v
                search.expand_step(
                    self.logits, self.values, noise, sp.alpha, sp.eps, self.pending, self.leaf, self.path,
                    self.path_len, self.is_full, self.t_move, self.t_prior, self.t_N, self.t_W, self.t_first,
                    self.t_nkids, self.t_mover, self.n_nodes, self.sims_done)
            for g in np.flatnonzero(self.over & (game_of >= 0)):
                finish(g, game_of[g])
                if nxt < n_games:
                    self.start(g)
                    setup(g, nxt)
                    game_of[g] = nxt
                    nxt += 1
                else:
                    game_of[g] = -1


def self_play(net, n_games: int, sims: int, sp: SearchParams, slots: int = 256, cap: int = MAX_MOVES):
    """Self-play games with the network on both sides.

    Returns a dict: recs (n, 41) int8 positions, pis (n, 72) float32 visit distributions, zs (n,)
    float32 game results for the player to move (+1 win, -1 loss, 0 draw), game (n,) the game each
    position came from (positions of a game are in order), and per game: moves
    (games, cap) int64 padded with -1, length, result (winner or 2 = draw), kind (fast.WIN_KINDS).
    """
    net = inference_net(net)
    S = Slots(min(slots, n_games), max(sims, sp.sims_fast), cap)
    S.side_sims[:] = sims
    recs, pis, zs, gidx = [], [], [], []
    moves = np.full((n_games, cap), -1, np.int64)
    length = np.zeros(n_games, np.int64)
    result = np.zeros(n_games, np.int64)
    kind = np.zeros(n_games, np.int64)

    def setup(g, i):
        pass

    def finish(g, i):
        s = S.root[g]
        moves[i] = S.moves[g]
        length[i], result[i], kind[i] = s[N_MOVES], s[RESULT], s[WIN_KIND]
        n = S.n_smp[g]
        rec = S.smp_rec[g, :n].copy()
        to_move = rec[:, TO_MOVE]
        z = np.zeros(n, np.float32) if s[RESULT] == DRAW_RESULT else np.where(to_move == s[RESULT], 1.0, -1.0)
        recs.append(rec)
        pis.append(S.smp_pi[g, :n].copy())
        zs.append(z.astype(np.float32))
        gidx.append(np.full(n, i, np.int64))

    S.run([net], n_games, setup, finish, sp, record=True, noise=True)
    return {
        "recs": np.concatenate(recs), "pis": np.concatenate(pis), "zs": np.concatenate(zs),
        "game": np.concatenate(gidx),
        "moves": moves, "length": length, "result": result, "kind": kind,
    }


def generate_games(net, n_games: int, sims: int, sp: SearchParams, slots: int = 1024,
                   cap: int = MAX_MOVES):
    """Games with the network on both sides, for datasets: no noise, nothing recorded.

    sims = 1 plays straight from the policy (one network evaluation per move). Moves before
    sp.temp_moves are sampled with sp.temperature; immediate wins are always taken.
    Returns moves (n, cap) uint8 tokens padded with PAD = 0, length, result (winner or 2 = draw)
    and win kind (fast.WIN_KINDS).
    """
    net = inference_net(net)
    S = Slots(min(slots, n_games), sims, cap)
    S.side_sims[:] = sims
    moves = np.zeros((n_games, cap), np.uint8)
    length = np.zeros(n_games, np.int64)
    result = np.zeros(n_games, np.int64)
    kind = np.zeros(n_games, np.int64)

    def finish(g, i):
        s = S.root[g]
        L = s[N_MOVES]
        moves[i, :L] = S.moves[g, :L]
        length[i], result[i], kind[i] = L, s[RESULT], s[WIN_KIND]

    S.run([net], n_games, lambda g, i: None, finish, sp)
    return moves, length, result, kind


def match(a, b, n_games: int, sp: SearchParams | None = None, slots: int = 256, cap: int = MAX_MOVES):
    """n_games between players a and b (NetPlayer or built-in id), alternating who moves first.

    Returns per-game arrays like fast.match: winner (0 = a, 1 = b, 2 = draw), length, win kind.
    """
    sp = sp or SearchParams()
    players = [a, b]
    nets = []
    for pl in players:
        if isinstance(pl, NetPlayer):
            nets.append(inference_net(pl.net))
    max_sims = max([pl.sims for pl in players if isinstance(pl, NetPlayer)] + [1])
    S = Slots(min(slots, n_games), max_sims, cap)
    winner = np.zeros(n_games, np.int64)
    length = np.zeros(n_games, np.int64)
    kind = np.zeros(n_games, np.int64)

    def setup(g, i):
        a_first = i % 2 == 0
        net_idx = 0
        for who, pl in enumerate(players):
            color = (0 if a_first else 1) if who == 0 else (1 if a_first else 0)
            if isinstance(pl, NetPlayer):
                S.side_pid[g, color] = -1
                S.side_net[g, color] = net_idx
                S.side_sims[g, color] = pl.sims
                net_idx += 1
            else:
                S.side_pid[g, color] = pl

    def finish(g, i):
        s = S.root[g]
        a_first = i % 2 == 0
        r = s[RESULT]
        winner[i] = 2 if r == DRAW_RESULT else (0 if (r == 0) == a_first else 1)
        length[i], kind[i] = s[N_MOVES], s[WIN_KIND]

    S.run(nets, n_games, setup, finish, sp)
    return winner, length, kind


def choose_moves(net, states, sims: int, sp: SearchParams | None = None, slots: int = 256):
    """The network search's move (token) in each of the given positions (fast engine states)."""
    sp = sp or SearchParams()
    net = inference_net(net)
    S = Slots(min(slots, len(states)), sims)
    S.side_sims[:] = sims
    out = np.zeros(len(states), np.int64)

    def setup(g, i):
        S.root[g] = states[i]
        S.move_limit[g] = states[i][N_MOVES] + 1

    def finish(g, i):
        out[i] = S.moves[g, states[i][N_MOVES]]

    S.run([net], len(states), setup, finish, sp)
    return out
