import numpy as np

from boop.engine import (CAT, DRAW_RESULT, KITTEN, N_PIECES, ONGOING, WINDOWS, Game, move_token, piece,
                         random_game)


def place(g, cells):
    """Put pieces directly on the board: {cell: code}; adjusts pools to keep 8 pieces each."""
    for cell, code in cells.items():
        g.board[cell] = code
        p, k = (code - 1) // 2, (code - 1) % 2
        if g.pool[p, k] > 0:
            g.pool[p, k] -= 1
        else:  # need a cat that wasn't earned: convert a pooled kitten
            g.pool[p, KITTEN] -= 1


def test_windows():
    # 6x6, three in a row: 4*6 horizontal + 4*6 vertical + 4*4*2 diagonal
    assert len(WINDOWS) == 24 + 24 + 32
    assert WINDOWS == sorted(WINDOWS)


def test_push_and_block_and_off_board():
    g = Game()
    # cell 14 = (2,2). Neighbours: 7 (1,1) -> pushed to 0 (0,0); 15 (2,3) blocked by 16
    place(g, {7: piece(1, KITTEN), 15: piece(1, KITTEN), 16: piece(1, KITTEN)})
    g.play(move_token(KITTEN, 14))
    assert g.board[7] == 0 and g.board[0] == piece(1, KITTEN)
    assert g.board[15] == piece(1, KITTEN) and g.board[16] == piece(1, KITTEN)
    g.check_invariants()


def test_off_board_returns_to_pool():
    g = Game()
    place(g, {0: piece(1, KITTEN)})
    assert g.pool[1, KITTEN] == 7
    g.play(move_token(KITTEN, 7))  # (1,1) pushes (0,0) off toward (-1,-1)
    assert g.board[0] == 0 and g.pool[1, KITTEN] == 8
    g.check_invariants()


def test_kitten_does_not_push_cat_but_cat_does():
    g = Game()
    place(g, {8: piece(1, CAT)})
    g.play(move_token(KITTEN, 14))  # (2,2); cat at (1,2) stays
    assert g.board[8] == piece(1, CAT)
    g2 = Game()
    g2.pool[0] = [7, 1]
    place(g2, {8: piece(1, CAT)})
    g2.play(move_token(CAT, 14))
    assert g2.board[8] == 0 and g2.board[2] == piece(1, CAT)


def test_graduation_three_kittens():
    g = Game()
    place(g, {30: piece(0, KITTEN), 31: piece(0, KITTEN)})
    g.play(move_token(KITTEN, 32))  # bottom row (5,0)-(5,2); pushes (5,1)? 31 is adjacent: pushed to 30? blocked
    # 31 is at (5,1); pushing away from (5,2) goes to (5,0) which is occupied -> stays
    assert (g.board[[30, 31, 32]] == 0).all()
    assert g.pool[0, CAT] == 3 and g.pool[0, KITTEN] == 5
    g.check_invariants()


def test_lexical_choice_of_four_in_a_row():
    g = Game()
    # bottom row (row 5 = cells 30..35): kittens at 30, 31, 32 and 35. Placing at 33 pushes nothing:
    # 32 is blocked by 31, and 34 is empty.
    place(g, {30: piece(0, KITTEN), 31: piece(0, KITTEN), 32: piece(0, KITTEN), 35: piece(0, KITTEN)})
    g.play(move_token(KITTEN, 33))
    # now 30..33 are four in a row (35 still there, 34 empty). Windows (30,31,32) and (31,32,33) both
    # qualify; the lexically smallest, (30,31,32), graduates.
    assert (g.board[[30, 31, 32]] == 0).all()
    assert g.board[33] == piece(0, KITTEN) and g.board[35] == piece(0, KITTEN)
    assert g.pool[0, CAT] == 3
    g.check_invariants()


def test_three_cats_win():
    g = Game()
    g.pool[0] = [5, 3]
    g.board[30] = g.board[31] = piece(0, CAT)
    g.pool[0, CAT] -= 2
    g.play(move_token(CAT, 32))
    assert g.result == 0


def test_auto_graduation_when_pool_empty():
    g = Game()
    cells = [0, 2, 4, 13, 15, 17, 24, 26]  # 8 kittens, no three in a row
    for c in cells:
        g.board[c] = piece(1, KITTEN)
    g.pool[1] = [0, 0]
    g.play(move_token(KITTEN, 35))  # player 0 moves (far corner, no pushes into them)
    # player 1 to move with an empty pool: lowest-numbered kitten graduates
    assert g.to_move == 1 and g.pool[1, CAT] == 1
    g.check_invariants()


def test_random_games_keep_invariants():
    rng = np.random.default_rng(0)
    for _ in range(50):
        g = Game()
        while g.result == ONGOING:
            legal = g.legal_moves()
            assert legal
            g.play(legal[rng.integers(len(legal))])
            g.check_invariants()
        assert g.result in (0, 1, DRAW_RESULT)
