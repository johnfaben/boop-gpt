# Boop: the rules as implemented

This is the exact rule set our game generator uses. Where the published rules leave a choice to
the player, we fix it deterministically ("lexical choice") so every game is a pure sequence of
placements.

## Board and pieces

- 6x6 board. Cells are numbered `row * 6 + col`, 0..35, row 0 at the top.
- Each player owns 8 pieces in total at all times. They start with 8 kittens in their pool and no cats.
- Player 0 moves first.

## A turn

1. **Place.** The player puts a kitten or a cat from their pool on any empty cell.
   (Which type is part of the move. Cats are only available after graduating kittens.)
2. **Boop.** Every piece in the 8 cells around the placed piece is pushed one cell directly away
   from it, both players' pieces alike, except:
   - a kitten does not push cats;
   - a piece whose destination cell is occupied does not move (no chain pushes);
   - a piece pushed off the board returns to its owner's pool (as the same type).
   All pushes are decided from the board as it was just after placement.
3. **Check for a win by three cats.** If the mover has three cats in a row (horizontal, vertical
   or diagonal), the mover wins. Otherwise, if the opponent now has three cats in a row (created
   by the boop), the opponent wins.
4. **Graduate.** For the mover, then the opponent: if the player has three of their own pieces in a
   row (any mix of kittens and cats), remove those three from the board. Each kitten removed is
   replaced by a cat in the player's pool (the kitten leaves the game); each cat removed returns
   to the pool. At most one line per player per turn.
   *Lexical choice:* among all qualifying three-in-a-row windows, take the one whose sorted cell
   numbers are smallest (as a tuple). This also picks three from a longer line.
5. **Check for a win by eight cats.** If the mover now has all 8 pieces on the board and all are cats,
   the mover wins.

## Running out of pieces

At the start of a turn, if the player has no pieces in their pool (all 8 on the board), they
graduate one kitten automatically: the kitten with the lowest cell number is removed and a cat
goes into the pool (lexical choice). No token is emitted for this: it is determined by the state.
If they had no kittens on the board, all 8 would be cats and they would already have won.

## Game end and length cap

- A game ends when someone wins.
- If no one has won after `MAX_MOVES` placements (default 200), the game is a draw.

## Where we depart from, or fill gaps in, the published rules

- Every player choice other than "which piece, where" is fixed lexically (steps 4 and the
  running-out rule).
- Lines created for the opponent by your boop are resolved on your turn (step 3 and 4), opponent after mover.
- Step order (cat win, then graduation, then eight-cats win) is our choice.
- The length cap and draw are ours; the published game has no draw.

## Tokens

- `PAD = 0`, `BOS = 1`
- Moves: `2 + type * 36 + cell`, type 0 = kitten, 1 = cat (72 move tokens, 2..73)
- End tokens after the last move: `WIN = 74` (the player who just moved won),
  `LOSS = 75` (their boop gave the opponent three cats), `DRAW = 76` (length cap).
