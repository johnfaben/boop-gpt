"""Boop engine. The rules are in RULES.md; this follows them step by step.

Board: int8 array of 36 cells, 0 empty, else piece code:
    1 = player 0 kitten, 2 = player 0 cat, 3 = player 1 kitten, 4 = player 1 cat
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIZE = 6
N_CELLS = SIZE * SIZE
N_PIECES = 8
KITTEN, CAT = 0, 1
MAX_MOVES = 200

PAD, BOS = 0, 1
MOVE_OFFSET = 2
WIN, LOSS, DRAW = 74, 75, 76
VOCAB = 77

ONGOING, P0_WIN, P1_WIN, DRAW_RESULT = -1, 0, 1, 2

DIRS8 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def piece(player: int, kind: int) -> int:
    return 1 + 2 * player + kind


def owner(code: int) -> int:
    return (code - 1) // 2


def kind_of(code: int) -> int:
    return (code - 1) % 2


def _windows() -> list[tuple[int, int, int]]:
    """All three-in-a-row windows, as sorted cell triples, in lexical order."""
    out = set()
    for r in range(SIZE):
        for c in range(SIZE):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(3)]
                if all(0 <= rr < SIZE and 0 <= cc < SIZE for rr, cc in cells):
                    out.add(tuple(sorted(rr * SIZE + cc for rr, cc in cells)))
    return sorted(out)


WINDOWS = _windows()
WINDOW_ARR = np.array(WINDOWS, dtype=np.int64)


def move_token(kind: int, cell: int) -> int:
    return MOVE_OFFSET + kind * N_CELLS + cell


def decode_move(token: int) -> tuple[int, int]:
    t = token - MOVE_OFFSET
    return t // N_CELLS, t % N_CELLS


@dataclass
class Game:
    board: np.ndarray = field(default_factory=lambda: np.zeros(N_CELLS, dtype=np.int8))
    pool: np.ndarray = field(default_factory=lambda: np.array([[N_PIECES, 0], [N_PIECES, 0]], dtype=np.int64))
    to_move: int = 0
    n_moves: int = 0
    result: int = ONGOING
    cap: int = MAX_MOVES
    # per-move statistics of the last move
    last_pushed: int = 0
    last_off_board: int = 0
    last_graduations: int = 0
    win_kind: str = ""          # "three_cats", "opp_three_cats", "eight_cats" or "cap"

    def copy(self) -> "Game":
        g = Game(self.board.copy(), self.pool.copy(), self.to_move, self.n_moves, self.result)
        return g

    # ---- legality -------------------------------------------------------------------------
    def start_turn(self) -> None:
        """Automatic graduation when the player to move has nothing in their pool."""
        p = self.to_move
        if self.pool[p].sum() == 0:
            kittens = np.flatnonzero(self.board == piece(p, KITTEN))
            assert len(kittens), "all-cat board should already have been a win"
            self.board[kittens[0]] = 0
            self.pool[p, CAT] += 1

    def legal_moves(self) -> list[int]:
        """Legal move tokens for the player to move (call start_turn first)."""
        if self.result != ONGOING:
            return []
        empty = np.flatnonzero(self.board == 0)
        out = []
        for kind in (KITTEN, CAT):
            if self.pool[self.to_move, kind] > 0:
                out.extend(move_token(kind, int(c)) for c in empty)
        return out

    # ---- playing a move -------------------------------------------------------------------
    def play(self, token: int) -> None:
        assert self.result == ONGOING
        kind, cell = decode_move(token)
        p = self.to_move
        assert self.board[cell] == 0 and self.pool[p, kind] > 0, "illegal move"
        self.board[cell] = piece(p, kind)
        self.pool[p, kind] -= 1

        self._boop(cell, kind)
        self.n_moves += 1

        # 3. three cats in a row: mover first, then opponent
        for who in (p, 1 - p):
            if self._lines(who, cats_only=True):
                self.result = who
                self.win_kind = "three_cats" if who == p else "opp_three_cats"
                return
        # 4. graduation: mover, then opponent; lexically first window only
        self.last_graduations = 0
        for who in (p, 1 - p):
            lines = self._lines(who, cats_only=False)
            if lines:
                for c in lines[0]:
                    self.board[c] = 0
                    self.pool[who, CAT] += 1  # kitten -> cat; cat -> back to pool as a cat
                self.last_graduations += 1
        # 5. all eight pieces on the board are cats
        if (self.board == piece(p, CAT)).sum() == N_PIECES:
            self.result = p
            self.win_kind = "eight_cats"
            return
        if self.n_moves >= self.cap:
            self.result = DRAW_RESULT
            self.win_kind = "cap"
            return
        self.to_move = 1 - p
        self.start_turn()

    def _boop(self, cell: int, kind: int) -> None:
        r0, c0 = divmod(cell, SIZE)
        before = self.board.copy()
        pushed = off = 0
        for dr, dc in DIRS8:
            r, c = r0 + dr, c0 + dc
            if not (0 <= r < SIZE and 0 <= c < SIZE):
                continue
            n = r * SIZE + c
            v = int(before[n])
            if v == 0 or (kind == KITTEN and kind_of(v) == CAT):
                continue
            r2, c2 = r + dr, c + dc
            if not (0 <= r2 < SIZE and 0 <= c2 < SIZE):
                self.board[n] = 0
                self.pool[owner(v), kind_of(v)] += 1
                pushed += 1
                off += 1
            elif before[r2 * SIZE + c2] == 0:
                self.board[n] = 0
                self.board[r2 * SIZE + c2] = v
                pushed += 1
        self.last_pushed, self.last_off_board = pushed, off

    def _lines(self, who: int, cats_only: bool) -> list[tuple[int, int, int]]:
        b = self.board[WINDOW_ARR]
        if cats_only:
            ok = (b == piece(who, CAT)).all(1)
        else:
            ok = ((b == piece(who, KITTEN)) | (b == piece(who, CAT))).all(1)
        return [WINDOWS[i] for i in np.flatnonzero(ok)]

    def check_invariants(self) -> None:
        for p in (0, 1):
            on_board = ((self.board == piece(p, KITTEN)) | (self.board == piece(p, CAT))).sum()
            assert on_board + self.pool[p].sum() == N_PIECES, (p, on_board, self.pool[p])

    def render(self) -> str:
        sym = {0: ".", 1: "r", 2: "R", 3: "y", 4: "Y"}
        rows = [" ".join(sym[int(v)] for v in self.board[r * SIZE:(r + 1) * SIZE]) for r in range(SIZE)]
        return "\n".join(rows) + f"\npools: p0 {self.pool[0].tolist()} p1 {self.pool[1].tolist()} (kittens, cats)"


def random_game(rng: np.random.Generator, max_moves: int = MAX_MOVES, stats: dict | None = None):
    """Play one uniformly random game. Returns (move tokens, result, win_kind).

    max_moves above MAX_MOVES lets you see natural game lengths (the engine's own cap is raised).
    """
    g = Game()
    g.cap = max_moves
    moves = []
    while g.result == ONGOING:
        legal = g.legal_moves()
        tok = legal[rng.integers(len(legal))]
        g.play(tok)
        moves.append(tok)
        if stats is not None:
            stats["pushed"].append(g.last_pushed)
            stats["off_board"].append(g.last_off_board)
            stats["graduations"].append(g.last_graduations)
            stats["n_legal"].append(len(legal))
    return moves, g.result, g.win_kind


def end_token(moves: list[int], result: int) -> int:
    if result == DRAW_RESULT:
        return DRAW
    last_mover = (len(moves) - 1) % 2
    return WIN if result == last_mover else LOSS
