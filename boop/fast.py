"""Numba-compiled Boop engine and players. Same rules as boop/engine.py (the readable reference),
checked move-for-move against it in tests/test_fast.py.

The whole game state is one int64 array of length STATE_LEN, so copying a position is cheap:
    [0:36]  board (0 empty, 1 p0 kitten, 2 p0 cat, 3 p1 kitten, 4 p1 cat)
    [36:40] pools: p0 kittens, p0 cats, p1 kittens, p1 cats
    TO_MOVE, N_MOVES, RESULT (-1 ongoing, 0/1 winner, 2 draw), WIN_KIND (see WIN_KINDS),
    GRAD_MOVER, GRAD_OPP (lines graduated on the last move), PUSHED, OFF (pieces pushed / off board)
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .engine import MAX_MOVES, MOVE_OFFSET, N_CELLS, N_PIECES, SIZE, WINDOW_ARR

STATE_LEN = 48
POOL = 36
TO_MOVE, N_MOVES, RESULT, WIN_KIND = 40, 41, 42, 43
GRAD_MOVER, GRAD_OPP, PUSHED, OFF = 44, 45, 46, 47
ONGOING, DRAW_RESULT = -1, 2
WIN_KINDS = ("none", "three_cats", "opp_three_cats", "eight_cats", "cap")

WINDOWS = np.ascontiguousarray(WINDOW_ARR)
DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int64)
DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int64)

# Player ids for the arena
RANDOM, GREEDY, LOOKAHEAD = 0, 1, 2
PLAYER_NAMES = ("random", "greedy", "lookahead")


@njit(cache=True)
def new_state() -> np.ndarray:
    s = np.zeros(STATE_LEN, dtype=np.int64)
    s[POOL + 0] = N_PIECES
    s[POOL + 2] = N_PIECES
    s[RESULT] = ONGOING
    return s


@njit(cache=True)
def _first_line(s, who, cats_only):
    """Index into WINDOWS of the lexically first line owned by `who`, or -1."""
    kit, cat = 1 + 2 * who, 2 + 2 * who
    for w in range(WINDOWS.shape[0]):
        ok = True
        for j in range(3):
            v = s[WINDOWS[w, j]]
            if not (v == cat or (not cats_only and v == kit)):
                ok = False
                break
        if ok:
            return w
    return -1


@njit(cache=True)
def legal_moves(s, out) -> int:
    """Write legal move tokens into `out` (length >= 72); return how many."""
    if s[RESULT] != ONGOING:
        return 0
    p = s[TO_MOVE]
    n = 0
    for kind in range(2):
        if s[POOL + 2 * p + kind] > 0:
            for c in range(N_CELLS):
                if s[c] == 0:
                    out[n] = MOVE_OFFSET + kind * N_CELLS + c
                    n += 1
    return n


@njit(cache=True)
def play(s, token, cap):
    """Play a move token in place (must be legal)."""
    t = token - MOVE_OFFSET
    kind, cell = t // N_CELLS, t % N_CELLS
    p = s[TO_MOVE]
    s[cell] = 1 + 2 * p + kind
    s[POOL + 2 * p + kind] -= 1

    # boop: decide every push from the board just after placement
    before = s[:N_CELLS].copy()
    r0, c0 = cell // SIZE, cell % SIZE
    pushed = 0
    off = 0
    for d in range(8):
        r, c = r0 + DR[d], c0 + DC[d]
        if r < 0 or r >= SIZE or c < 0 or c >= SIZE:
            continue
        nb = r * SIZE + c
        v = before[nb]
        if v == 0 or (kind == 0 and (v - 1) % 2 == 1):
            continue
        r2, c2 = r + DR[d], c + DC[d]
        if r2 < 0 or r2 >= SIZE or c2 < 0 or c2 >= SIZE:
            s[nb] = 0
            s[POOL + 2 * ((v - 1) // 2) + (v - 1) % 2] += 1
            pushed += 1
            off += 1
        elif before[r2 * SIZE + c2] == 0:
            s[nb] = 0
            s[r2 * SIZE + c2] = v
            pushed += 1
    s[PUSHED] = pushed
    s[OFF] = off
    s[N_MOVES] += 1
    s[GRAD_MOVER] = 0
    s[GRAD_OPP] = 0

    # three cats in a row: mover first, then opponent
    if _first_line(s, p, True) >= 0:
        s[RESULT] = p
        s[WIN_KIND] = 1
        return
    if _first_line(s, 1 - p, True) >= 0:
        s[RESULT] = 1 - p
        s[WIN_KIND] = 2
        return
    # graduation, mover then opponent, lexically first line only
    for i in range(2):
        who = p if i == 0 else 1 - p
        w = _first_line(s, who, False)
        if w >= 0:
            for j in range(3):
                s[WINDOWS[w, j]] = 0
                s[POOL + 2 * who + 1] += 1
            if i == 0:
                s[GRAD_MOVER] = 1
            else:
                s[GRAD_OPP] = 1
    # all eight of the mover's pieces on the board, all cats
    n_cats = 0
    for c in range(N_CELLS):
        if s[c] == 2 + 2 * p:
            n_cats += 1
    if n_cats == N_PIECES:
        s[RESULT] = p
        s[WIN_KIND] = 3
        return
    if s[N_MOVES] >= cap:
        s[RESULT] = DRAW_RESULT
        s[WIN_KIND] = 4
        return
    # next player; automatic graduation if their pool is empty
    q = 1 - p
    s[TO_MOVE] = q
    if s[POOL + 2 * q] + s[POOL + 2 * q + 1] == 0:
        for c in range(N_CELLS):
            if s[c] == 1 + 2 * q:
                s[c] = 0
                s[POOL + 2 * q + 1] += 1
                break


# ---- players ------------------------------------------------------------------------------

@njit(cache=True)
def _opponent_can_win(s, cap, buf) -> bool:
    """After a move (s is the resulting position), can the player to move win immediately?"""
    q = s[TO_MOVE]
    n = legal_moves(s, buf)
    for i in range(n):
        s2 = s.copy()
        play(s2, buf[i], cap)
        if s2[RESULT] == q:
            return True
    return False


@njit(cache=True)
def choose(s, player, cap) -> int:
    """Pick a move token for the player to move.

    random:    uniform over legal moves
    greedy:    win now if possible; never hand the opponent three cats; otherwise prefer moves
               that graduate one of your lines and not theirs (ties broken at random)
    lookahead: greedy, and also avoid any move after which the opponent can win immediately
    """
    buf = np.empty(2 * N_CELLS, dtype=np.int64)
    n = legal_moves(s, buf)
    if player == RANDOM:
        return buf[np.random.randint(n)]
    p = s[TO_MOVE]
    reply_buf = np.empty(2 * N_CELLS, dtype=np.int64)
    best = -1e18
    best_tok = buf[0]
    for i in range(n):
        s2 = s.copy()
        play(s2, buf[i], cap)
        if s2[RESULT] == p:
            return buf[i]
        score = 0.0
        if s2[RESULT] == 1 - p:
            score -= 1e6
        else:
            score += s2[GRAD_MOVER] - s2[GRAD_OPP]
            if player == LOOKAHEAD and _opponent_can_win(s2, cap, reply_buf):
                score -= 1e3
        score += np.random.random() * 0.1  # random tie-break
        if score > best:
            best = score
            best_tok = buf[i]
    return best_tok


@njit(cache=True)
def play_game(p0, p1, seed, cap, moves_out) -> np.ndarray:
    """Play one game between player ids p0 (moves first) and p1. Writes tokens to moves_out."""
    np.random.seed(seed)
    s = new_state()
    while s[RESULT] == ONGOING:
        player = p0 if s[TO_MOVE] == 0 else p1
        tok = choose(s, player, cap)
        moves_out[s[N_MOVES]] = tok
        play(s, tok, cap)
    return s


@njit(cache=True, parallel=True)
def match(pa, pb, n_games, seed, cap):
    """n_games between player ids pa and pb, alternating who moves first.

    Returns per-game arrays: winner (0 = pa, 1 = pb, 2 = draw), length, win kind.
    """
    winner = np.empty(n_games, dtype=np.int64)
    length = np.empty(n_games, dtype=np.int64)
    kind = np.empty(n_games, dtype=np.int64)
    for i in prange(n_games):
        moves = np.empty(cap, dtype=np.int64)
        a_first = i % 2 == 0
        s = play_game(pa if a_first else pb, pb if a_first else pa, seed + i, cap, moves)
        r = s[RESULT]
        if r == DRAW_RESULT:
            winner[i] = 2
        elif (r == 0) == a_first:
            winner[i] = 0
        else:
            winner[i] = 1
        length[i] = s[N_MOVES]
        kind[i] = s[WIN_KIND]
    return winner, length, kind


@njit(cache=True, parallel=True)
def generate(p0, p1, n_games, seed, cap):
    """Generate games for training data: (n, cap) move tokens padded with -1, lengths, results."""
    moves = np.full((n_games, cap), -1, dtype=np.int64)
    length = np.empty(n_games, dtype=np.int64)
    result = np.empty(n_games, dtype=np.int64)
    for i in prange(n_games):
        s = play_game(p0, p1, seed + i, cap, moves[i])
        length[i] = s[N_MOVES]
        result[i] = s[RESULT]
    return moves, length, result
