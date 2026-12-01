# Rule scope and conventions

Source: [Wikipedia — Tiến lên](https://en.wikipedia.org/wiki/Ti%E1%BA%BFn_l%C3%AAn),
core rules and number-of-players subsection, accessed December 1, 2026.
Reference revision: [oldid=1381457940](https://en.wikipedia.org/w/index.php?title=Ti%E1%BA%BFn_l%C3%AAn&oldid=1381457940).

## Core rules implemented

- One 52-card deck; 2–4 players receive 13 cards each. Three may instead receive
  17. Undealt cards stay hidden and unused.
- Ascending ranks: 3 through ace, then 2. Ascending suits: spades, clubs,
  diamonds, hearts. Play proceeds clockwise.
- First hand: lowest dealt card opens **as a single**. Subsequent hand:
  previous first-out player leads freely; previous loser deals.
- Combinations: singles, pairs, triples, quartets, straights of at least three
  ranks, and consecutive pairs of at least three ranks. Sequences exclude 2
  and do not wrap. Ordinary responses match type and length and beat the
  highest card, including suit.
- Passing locks out ordinary play until the pile clears. Its winner leads;
  if already out, the next active clockwise player leads.
- Bombs against 2s: quartet beats a single/pair; consecutive pairs need at
  least 3/4/5 pairs against a single/pair/triple respectively. Thereafter,
  ordinary matching applies to the bomb's type and length.
- Empty hands leave play. The last nonempty hand loses.

## Explicit ambiguity resolutions

These operational details are simulator conventions, not additional claims
that the article uniquely specifies them.

1. **Interrupt priority (user selected).** After a single/pair/triple of 2s,
   offer every other active player a bomb-or-decline opportunity, clockwise
   from its player. The first accepted bomb cancels remaining opportunities.
   Ordinary play then resumes clockwise from the bomber, skipping passed and
   finished seats. A player cannot bomb their own current play.
2. **Passing versus bombing (user selected).** Passed players may interrupt.
   Successfully bombing removes their passed status for this pile. Merely
   declining an interrupt does not change passed status. Everyone else's
   passed status is preserved when someone bombs.
3. **Declines do not consume turns.** After all declines, resume the ordinary
   turn following the table owner, skipping passed/finished players. A player
   may decline the window and later bomb on their ordinary turn. Every newly
   played winning set of 2s opens a fresh window.
4. **No hidden eligibility leak.** Every eligible seat gets a window even
   when its only legal decision is decline. The turn schedule never signals
   whether that unseen hand actually contains a bomb.
5. **Finish immediately.** Playing a last card eliminates that player at once.
   If just one player remains, the game ends before further interrupts. If
   multiple players remain, a final play of 2s can still be bombed, but its
   already-finished player does not return. This follows immediate elimination
   rather than delaying finishes to the end of the pile.
6. **Equal-length responses.** A longer straight/double sequence cannot beat
   a shorter one through ordinary comparison. Cross-type bomb exceptions
   apply only to a current single/pair/triple of 2s; there is no invented bomb
   strength ladder allowing a quartet to beat an arbitrary double sequence.
7. **Dealing.** Choose the first dealer randomly and deal clockwise beginning
   with the next seat. The dealer is metadata, not a strategic action.
8. **Rewards.** All finishers receive +1; the last player receives -(n-1).
   This is the article's equal-stake outcome encoded as a zero-sum terminal
   reward. First-out order is recorded separately. Nonterminal rewards are 0.

## Configuration boundaries

Defaults are `GameConfig(num_players=2, cards_per_player=13,
out_of_turn_bombs=True, allow_passed_bombs=True)`.

For shorter debugging or curriculum games, any positive hand size fitting in
one deck is allowed. Sizes other than 13 (or 17 for three players) are custom
experiments, not the article's standard deals.

`out_of_turn_bombs=False` and `allow_passed_bombs=False` are optional alternate
rules for controlled comparisons. They are **not** the selected default.

The separate VC variant (automatic wins, trading, different slams/opening)
and 5–8-player doubled-deck variants are intentionally outside this project's
2–4-player core-rule scope. No betting, drinking, or UI is included. The optional
RL layer uses these rules unchanged.
