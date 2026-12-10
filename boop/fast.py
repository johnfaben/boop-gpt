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
MCTS_BASE = 1000          # player id MCTS_BASE + N = MCTS with N simulations per move, random rollouts
ROLLOUT_STRIDE = 1_000_000  # + ROLLOUT_STRIDE * policy: 0 = random rollouts, 1 = greedy rollouts
RANDOM_ROLLOUT, GREEDY_ROLLOUT = 0, 1
C_UCT = 1.4               # exploration constant (about sqrt 2)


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


def mcts_player(sims: int, rollout: int = RANDOM_ROLLOUT) -> int:
    """Player id for MCTS with `sims` simulations per move and the given rollout policy."""
    return MCTS_BASE + ROLLOUT_STRIDE * rollout + sims


def player_name(pid: int) -> str:
    if pid < MCTS_BASE:
        return PLAYER_NAMES[pid]
    rollout, sims = divmod(pid - MCTS_BASE, ROLLOUT_STRIDE)
    return ("g" if rollout == GREEDY_ROLLOUT else "") + f"mcts{sims}"


def player_id(name: str) -> int:
    """Inverse of player_name: random, greedy, lookahead, mctsN, gmctsN."""
    if name.startswith("gmcts"):
        return mcts_player(int(name[5:]), GREEDY_ROLLOUT)
    if name.startswith("mcts"):
        return mcts_player(int(name[4:]))
    return PLAYER_NAMES.index(name)


@njit(cache=True)
def _heuristic_move(s, cap, lookahead, buf, reply_buf) -> int:
    """The greedy (lookahead=False) or lookahead (True) move for the player to move."""
    n = legal_moves(s, buf)
    p = s[TO_MOVE]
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
            if lookahead and _opponent_can_win(s2, cap, reply_buf):
                score -= 1e3
        score += np.random.random() * 0.1  # random tie-break
        if score > best:
            best = score
            best_tok = buf[i]
    return best_tok


@njit(cache=True)
def _rollout(s, cap, policy) -> int:
    """Play s (a copy) to the end with random or greedy moves for both sides; return the result."""
    buf = np.empty(2 * N_CELLS, dtype=np.int64)
    buf2 = np.empty(2 * N_CELLS, dtype=np.int64)
    while s[RESULT] == ONGOING:
        if policy == GREEDY_ROLLOUT:
            tok = _heuristic_move(s, cap, False, buf, buf2)
        else:
            n = legal_moves(s, buf)
            tok = buf[np.random.randint(n)]
        play(s, tok, cap)
    return s[RESULT]


@njit(cache=True)
def mcts_search(root, sims, c_uct, cap, policy=0):
    """Monte Carlo tree search with UCT selection and rollouts (random or greedy, see _rollout).

    The tree stores moves and statistics only; a node's position is rebuilt by replaying the
    moves from the root. Each node's `wins` are from the point of view of the player who made
    the node's move. Returns (legal moves at the root, visit counts, wins) for the root's children.
    """
    max_nodes = 1 + sims * 2 * N_CELLS
    move = np.zeros(max_nodes, dtype=np.int64)
    mover = np.zeros(max_nodes, dtype=np.int64)       # player who made the move into this node
    first = np.full(max_nodes, -1, dtype=np.int64)    # first child index (-1 = not expanded)
    n_kids = np.zeros(max_nodes, dtype=np.int64)
    visits = np.zeros(max_nodes, dtype=np.float64)
    wins = np.zeros(max_nodes, dtype=np.float64)
    n_nodes = 1
    buf = np.empty(2 * N_CELLS, dtype=np.int64)
    path = np.empty(cap + 2, dtype=np.int64)

    for _ in range(sims):
        s = root.copy()
        node = 0
        depth = 0
        path[0] = 0
        # 1. selection: walk down through expanded nodes by the UCT rule
        while first[node] >= 0 and s[RESULT] == ONGOING:
            best, best_child = -1.0, -1
            log_n = np.log(visits[node])
            for k in range(n_kids[node]):
                ch = first[node] + k
                if visits[ch] == 0:
                    score = 1e9 + np.random.random()  # try unvisited children first, in random order
                else:
                    score = wins[ch] / visits[ch] + c_uct * np.sqrt(log_n / visits[ch])
                if score > best:
                    best, best_child = score, ch
            node = best_child
            play(s, move[node], cap)
            depth += 1
            path[depth] = node
        # 2. expansion: add all children of a leaf that has been visited before
        if s[RESULT] == ONGOING and (visits[node] > 0 or node == 0):
            n = legal_moves(s, buf)
            first[node] = n_nodes
            n_kids[node] = n
            p = s[TO_MOVE]
            for k in range(n):
                move[n_nodes + k] = buf[k]
                mover[n_nodes + k] = p
            n_nodes += n
            node = first[node] + np.random.randint(n)
            play(s, move[node], cap)
            depth += 1
            path[depth] = node
        # 3. simulation: random rollout to the end of the game
        result = s[RESULT] if s[RESULT] != ONGOING else _rollout(s, cap, policy)
        # 4. backpropagation: update every node on the path
        for d in range(depth + 1):
            nd = path[d]
            visits[nd] += 1
            if result == DRAW_RESULT:
                wins[nd] += 0.5
            elif d > 0 and result == mover[nd]:
                wins[nd] += 1.0
    k0 = first[0]
    nk = n_kids[0]
    return move[k0:k0 + nk].copy(), visits[k0:k0 + nk].copy(), wins[k0:k0 + nk].copy()


@njit(cache=True)
def choose(s, player, cap) -> int:
    """Pick a move token for the player to move.

    random:    uniform over legal moves
    greedy:    win now if possible; never hand the opponent three cats; otherwise prefer moves
               that graduate one of your lines and not theirs (ties broken at random)
    lookahead: greedy, and also avoid any move after which the opponent can win immediately
    mctsN:     MCTS with N simulations and random rollouts; plays the most-visited move
    gmctsN:    the same with greedy rollouts
    """
    if player >= MCTS_BASE:
        # Take an immediate win if there is one. Plain MCTS can't tell "wins now" from "wins
        # later against a random opponent" when rollouts from every move are nearly all wins.
        buf = np.empty(2 * N_CELLS, dtype=np.int64)
        n = legal_moves(s, buf)
        for i in range(n):
            s2 = s.copy()
            play(s2, buf[i], cap)
            if s2[RESULT] == s[TO_MOVE]:
                return buf[i]
        policy = (player - MCTS_BASE) // ROLLOUT_STRIDE
        sims = (player - MCTS_BASE) % ROLLOUT_STRIDE
        moves, visits, _ = mcts_search(s, sims, C_UCT, cap, policy)
        return moves[np.argmax(visits)]
    buf = np.empty(2 * N_CELLS, dtype=np.int64)
    n = legal_moves(s, buf)
    if player == RANDOM:
        return buf[np.random.randint(n)]
    reply_buf = np.empty(2 * N_CELLS, dtype=np.int64)
    return _heuristic_move(s, cap, player == LOOKAHEAD, buf, reply_buf)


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
