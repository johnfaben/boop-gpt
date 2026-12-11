"""Batched PUCT tree search for the AlphaZero-style player (Numba).

Many games run side by side, one search tree per game slot. Each step of the driver
(boop/az/play.py) is:

  select_step  (Numba, parallel over slots): run simulations in every slot until it reaches a leaf
               that needs a network evaluation, and write that leaf's input planes into X. When a
               slot's search for the current move is finished, the move is chosen, recorded and
               played here; built-in players (random, lookahead, mctsN, ...) also move here.
  network      (PyTorch): policy logits and value for every pending leaf at once.
  expand_step  (Numba, parallel): give the leaf its children with the network's priors, and back
               the value up the path.

Trees hold moves and statistics only; a node's position is rebuilt by replaying moves from the
root. Values are in [-1, 1]. A node's W is from the point of view of the player who made the move
into it (the root's "mover" is the opponent of the player to move there).

Selection is PUCT: Q + c_puct * P * sqrt(N_parent) / (1 + N). Unvisited children get
Q = (parent's value for the player choosing) - fpu_red ("first play urgency").
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..engine import MOVE_OFFSET, N_CELLS, N_PIECES
from ..fast import DRAW_RESULT, N_MOVES, ONGOING, POOL, RESULT, TO_MOVE, choose, legal_moves, play

N_ACTIONS = 2 * N_CELLS
N_PLANES = 9
REC_LEN = 41  # a stored position: board (36), pools (4), player to move; the same as state[:41]


@njit(cache=True)
def encode(s, x):
    """Input planes for position s (reads s[:41] only, so works on states and records).

    x: (9, 36) float32. Planes: my kittens, my cats, their kittens, their cats (from the point of
    view of the player to move), the four pool counts / 8 (mine: kittens, cats; theirs: kittens,
    cats) as constant planes, and a plane of ones.
    """
    p = s[TO_MOVE]
    q = 1 - p
    mk = s[POOL + 2 * p] / N_PIECES
    mc = s[POOL + 2 * p + 1] / N_PIECES
    tk = s[POOL + 2 * q] / N_PIECES
    tc = s[POOL + 2 * q + 1] / N_PIECES
    for c in range(N_CELLS):
        for k in range(4):
            x[k, c] = 0.0
        v = s[c]
        if v > 0:
            who = (v - 1) // 2
            kind = (v - 1) % 2
            x[(0 if who == p else 2) + kind, c] = 1.0
        x[4, c] = mk
        x[5, c] = mc
        x[6, c] = tk
        x[7, c] = tc
        x[8, c] = 1.0


@njit(cache=True)
def legal_mask(s, m):
    """m[a] = True if action a (kind * 36 + cell) is legal in s (reads s[:41] only)."""
    p = s[TO_MOVE]
    for kind in range(2):
        has = s[POOL + 2 * p + kind] > 0
        for c in range(N_CELLS):
            m[kind * N_CELLS + c] = has and s[c] == 0


@njit(cache=True, parallel=True)
def encode_batch(recs, X, M):
    """Encode stored positions (n, 41) into planes X (n, 9, 36) and legal masks M (n, 72)."""
    for i in prange(recs.shape[0]):
        encode(recs[i], X[i])
        legal_mask(recs[i], M[i])


@njit(cache=True)
def _winning_move(s, cap, buf):
    """A move that wins immediately for the player to move, or -1."""
    n = legal_moves(s, buf)
    p = s[TO_MOVE]
    for i in range(n):
        s2 = s.copy()
        play(s2, buf[i], cap)
        if s2[RESULT] == p:
            return buf[i]
    return -1


@njit(cache=True)
def _pick_child(g, node, c_puct, fpu_red, t_prior, t_N, t_W, t_first, t_nkids):
    n_par = t_N[g, node]
    sq = np.sqrt(n_par)
    fpu = -t_W[g, node] / n_par - fpu_red if n_par > 0 else 0.0
    best = -1e30
    best_ch = -1
    f = t_first[g, node]
    for k in range(t_nkids[g, node]):
        ch = f + k
        n = t_N[g, ch]
        q = t_W[g, ch] / n if n > 0 else fpu
        u = q + c_puct * t_prior[g, ch] * sq / (1.0 + n)
        if u > best:
            best = u
            best_ch = ch
    return best_ch


@njit(cache=True)
def _record(g, s, tok, smp_rec, smp_pi, n_smp):
    """Store position s with a one-hot policy target on tok (used for immediate wins)."""
    i = n_smp[g]
    for j in range(REC_LEN):
        smp_rec[g, i, j] = s[j]
    smp_pi[g, i, :] = 0.0
    smp_pi[g, i, tok - MOVE_OFFSET] = 1.0
    n_smp[g] = i + 1


@njit(cache=True)
def _finish_move(g, s, temp, temperature, rec, t_move, t_prior, t_N, t_first, t_nkids, smp_rec, smp_pi,
                 n_smp):
    """Choose the move at the root after search; optionally store the visit distribution.

    If temp, sample in proportion to visits ** (1 / temperature), or to prior ** (1 / temperature)
    when only the root was evaluated (a one-simulation search: play straight from the policy).
    Otherwise take the most visited move (the highest prior after a one-simulation search).
    """
    f = t_first[g, 0]
    nk = t_nkids[g, 0]
    total = 0.0
    for k in range(nk):
        total += t_N[g, f + k]
    best = 0
    if temp:
        w = np.empty(nk, dtype=np.float64)
        wsum = 0.0
        for k in range(nk):
            x = t_N[g, f + k] if total > 0.0 else t_prior[g, f + k]
            w[k] = x ** (1.0 / temperature) if x > 0.0 else 0.0
            wsum += w[k]
        r = np.random.random() * wsum
        acc = 0.0
        best = nk - 1
        for k in range(nk):
            acc += w[k]
            if acc > r:
                best = k
                break
    elif total == 0.0:  # only the root was evaluated: follow the prior
        for k in range(nk):
            if t_prior[g, f + k] > t_prior[g, f + best]:
                best = k
    else:  # most visits, ties broken at random
        bv = -1.0
        for k in range(nk):
            v = t_N[g, f + k] + 0.5 * np.random.random()
            if v > bv:
                bv = v
                best = k
    if rec and total > 0.0:
        i = n_smp[g]
        for j in range(REC_LEN):
            smp_rec[g, i, j] = s[j]
        smp_pi[g, i, :] = 0.0
        for k in range(nk):
            smp_pi[g, i, t_move[g, f + k] - MOVE_OFFSET] = t_N[g, f + k] / total
        n_smp[g] = i + 1
    return np.int64(t_move[g, f + best])


@njit(cache=True, parallel=True)
def select_step(root, move_limit, moves, side_pid, side_sims, sims_fast, p_full, record, open_random, temp_moves,
                temperature,
                c_puct, fpu_red, cap,
                t_move, t_prior, t_N, t_W, t_first, t_nkids, t_mover, n_nodes,
                sims_done, sims_target, is_full, path, path_len, leaf, pending, over, X,
                smp_rec, smp_pi, n_smp):
    """Advance every slot to its next leaf that needs a network evaluation (see module docstring).

    Per slot g and side (0, 1): side_pid[g, side] is a built-in player id, or -1 for the network
    search with side_sims[g, side] simulations. With probability 1 - p_full a move gets a cheap
    search of sims_fast simulations instead ("playout cap randomization"); only full searches are
    recorded as training samples, and only full searches get Dirichlet noise (in expand_step).
    The first open_random moves of every game are uniformly random; moves before temp_moves are
    sampled in proportion to visits ** (1 / temperature), later ones take the most visited. A
    slot's game also stops (over[g] = True) once move_limit[g] moves have been played.
    """
    G = root.shape[0]
    for g in prange(G):
        pending[g] = False
        if over[g]:
            continue
        buf = np.empty(N_ACTIONS, dtype=np.int64)
        s = root[g]
        while True:
            if s[RESULT] != ONGOING or s[N_MOVES] >= move_limit[g]:
                over[g] = True
                break
            p = s[TO_MOVE]
            if n_nodes[g] == 0:  # start of a move
                tok = -1
                if s[N_MOVES] < open_random:
                    n = legal_moves(s, buf)
                    tok = buf[np.random.randint(n)]
                elif side_pid[g, p] >= 0:
                    tok = choose(s, side_pid[g, p], cap)
                else:
                    tok = _winning_move(s, cap, buf)
                    if tok >= 0 and record:
                        _record(g, s, tok, smp_rec, smp_pi, n_smp)
                if tok >= 0:
                    moves[g, s[N_MOVES]] = tok
                    play(s, tok, cap)
                    continue
                # start a new search from this position
                n_nodes[g] = 1
                t_first[g, 0] = -1
                t_nkids[g, 0] = 0
                t_N[g, 0] = 0.0
                t_W[g, 0] = 0.0
                t_mover[g, 0] = 1 - p
                sims_done[g] = 0
                full = np.random.random() < p_full
                is_full[g] = full
                sims_target[g] = side_sims[g, p] if full else sims_fast
            if sims_done[g] >= sims_target[g]:
                tok = _finish_move(g, s, s[N_MOVES] < temp_moves, temperature, record and is_full[g],
                                   t_move, t_prior, t_N, t_first, t_nkids, smp_rec, smp_pi, n_smp)
                moves[g, s[N_MOVES]] = tok
                play(s, tok, cap)
                n_nodes[g] = 0
                continue
            # one simulation: walk down by PUCT to an unexpanded node or the end of the game
            ls = leaf[g]
            ls[:] = s
            node = 0
            d = 0
            path[g, 0] = 0
            while t_first[g, node] >= 0 and ls[RESULT] == ONGOING:
                node = _pick_child(g, node, c_puct, fpu_red, t_prior, t_N, t_W, t_first, t_nkids)
                play(ls, np.int64(t_move[g, node]), cap)
                d += 1
                path[g, d] = node
            path_len[g] = d + 1
            if ls[RESULT] != ONGOING:  # game over in the tree: back up the exact result
                r = ls[RESULT]
                for i in range(d + 1):
                    nd = path[g, i]
                    t_N[g, nd] += 1.0
                    if r != DRAW_RESULT:
                        t_W[g, nd] += 1.0 if t_mover[g, nd] == r else -1.0
                sims_done[g] += 1
                continue
            encode(ls, X[g])
            pending[g] = True
            break


@njit(cache=True, parallel=True)
def expand_step(logits, values, noise, alpha, eps, pending, leaf, path, path_len, is_full,
                t_move, t_prior, t_N, t_W, t_first, t_nkids, t_mover, n_nodes, sims_done):
    """Expand each pending leaf with priors softmax(logits) over its legal moves (Dirichlet noise
    mixed in at the root of full searches if noise), and back up the network's value."""
    G = leaf.shape[0]
    for g in prange(G):
        if not pending[g]:
            continue
        buf = np.empty(N_ACTIONS, dtype=np.int64)
        s = leaf[g]
        n = legal_moves(s, buf)
        p = s[TO_MOVE]
        node = path[g, path_len[g] - 1]
        f = n_nodes[g]
        mx = -1e30
        for k in range(n):
            mx = max(mx, logits[g, buf[k] - MOVE_OFFSET])
        tot = 0.0
        for k in range(n):
            e = np.exp(logits[g, buf[k] - MOVE_OFFSET] - mx)
            t_prior[g, f + k] = e
            tot += e
        add_noise = noise and node == 0 and is_full[g]
        gam = np.empty(n, dtype=np.float64)
        gsum = 0.0
        if add_noise:
            for k in range(n):
                gam[k] = np.random.gamma(alpha, 1.0)
                gsum += gam[k]
        for k in range(n):
            pr = t_prior[g, f + k] / tot
            if add_noise and gsum > 0:
                pr = (1 - eps) * pr + eps * gam[k] / gsum
            t_prior[g, f + k] = pr
            t_move[g, f + k] = buf[k]
            t_first[g, f + k] = -1
            t_nkids[g, f + k] = 0
            t_N[g, f + k] = 0.0
            t_W[g, f + k] = 0.0
            t_mover[g, f + k] = p
        t_first[g, node] = f
        t_nkids[g, node] = n
        n_nodes[g] = f + n
        v = values[g]
        for i in range(path_len[g]):
            nd = path[g, i]
            t_N[g, nd] += 1.0
            t_W[g, nd] += v if t_mover[g, nd] == p else -v
        sims_done[g] += 1
