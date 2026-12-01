"""Deterministic, turn-based simulator with explicit out-of-turn bomb windows."""

import random
from collections.abc import Iterable, Sequence

from .cards import Card, DECK, canonical_cards
from .models import (
    Action, ActionKind, DECLINE_BOMB, EventKind, GameConfig, GameEvent,
    GameSnapshot, Observation, PASS, Phase, StepResult,
)
from .rules import Combination, can_beat, generate_combinations, is_bomb_against, is_bomb_target


class IllegalActionError(ValueError):
    """An action is well-formed but illegal at the current decision point."""


class Game:
    """One hand at a time. Player IDs are clockwise seats 0..n-1.

    Construction starts an independent first hand. reset() starts another
    independent hand; next_hand() instead carries over the previous winner
    and loser, as in a continuing match. Agents should use observe(), not
    snapshot(), which deliberately contains privileged debugging information.
    """

    def __init__(self, config: GameConfig | None = None, *, seed: int | None = None):
        self.config = config if config is not None else GameConfig()
        if not isinstance(self.config, GameConfig):
            raise ValueError("config must be a GameConfig")
        self._rng = random.Random(seed)
        self.reset()

    @property
    def current_player(self) -> int | None:
        return self._current_player

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def done(self) -> bool:
        return self._phase == Phase.TERMINAL

    def is_terminal(self) -> bool:
        return self.done

    @property
    def finish_order(self) -> tuple[int, ...]:
        """First out to last; includes the loser only once the hand ends."""
        return tuple(self._finish_order)

    @property
    def winner(self) -> int | None:
        """First player out, not the only successful player in a 3/4-player hand."""
        return self._finish_order[0] if self._finish_order else None

    @property
    def loser(self) -> int | None:
        return self._finish_order[-1] if self.done else None

    @property
    def history(self) -> tuple[GameEvent, ...]:
        return tuple(self._history)

    def _validate_player(self, player_id: int) -> None:
        if type(player_id) is not int or not 0 <= player_id < self.config.num_players:
            raise ValueError("player_id is not a valid seat")

    def reset(
        self, *, seed: int | None = None,
        hands: Sequence[Iterable[Card]] | None = None,
        previous_winner: int | None = None,
        previous_loser: int | None = None,
        dealer: int | None = None,
    ) -> Observation:
        """Start a hand; explicit seed restarts the private dealing RNG.

        hands is a test/scenario hook: it may contain unequal, nonempty hands.
        Omitted cards are undealt. Normal shuffled deals always use config's
        cards_per_player. Supply both previous seats for a subsequent hand.
        The previous loser must deal; first-hand dealer is random unless set.
        All input validation occurs before replacing the existing game state.
        """
        if (previous_winner is None) != (previous_loser is None):
            raise ValueError("provide both previous_winner and previous_loser")
        if previous_winner is not None:
            self._validate_player(previous_winner)
            self._validate_player(previous_loser)
            if previous_winner == previous_loser:
                raise ValueError("previous winner and loser must differ")
        if dealer is not None:
            self._validate_player(dealer)
            if previous_loser is not None and dealer != previous_loser:
                raise ValueError("the previous loser must deal a subsequent hand")
        prepared_hands = None
        if hands is not None:
            if len(hands) != self.config.num_players:
                raise ValueError("provide one hand per player")
            prepared_hands = [canonical_cards(hand) for hand in hands]
            if any(not hand for hand in prepared_hands):
                raise ValueError("initial hands must be nonempty")
            canonical_cards(card for hand in prepared_hands for card in hand)

        if seed is not None:
            self._rng.seed(seed)
        self._dealer = (previous_loser if previous_loser is not None else
                        dealer if dealer is not None else
                        self._rng.randrange(self.config.num_players))
        if prepared_hands is None:
            deck = list(DECK)
            self._rng.shuffle(deck)
            mutable_hands: list[list[Card]] = [[] for _ in range(self.config.num_players)]
            for index in range(self.config.num_players * self.config.cards_per_player):
                seat = (self._dealer + 1 + index) % self.config.num_players
                mutable_hands[seat].append(deck[index])
            prepared_hands = [tuple(sorted(hand)) for hand in mutable_hands]

        self._hands = prepared_hands
        dealt = {card for hand in self._hands for card in hand}
        self._undealt = tuple(card for card in DECK if card not in dealt)
        self._initial_sizes = tuple(len(hand) for hand in self._hands)
        self._played_cards: list[Card] = []
        self._pile_cards: list[Card] = []
        self._discarded_cards: list[Card] = []
        self._table: Combination | None = None
        self._table_owner: int | None = None
        self._passed: set[int] = set()
        self._finish_order: list[int] = []
        self._response_queue: list[int] = []
        self._history: list[GameEvent] = []
        self._pile_index = 0
        self._phase = Phase.NORMAL
        if previous_winner is None:
            self._opening_card = min(dealt)
            self._current_player = next(p for p, hand in enumerate(self._hands)
                                        if self._opening_card in hand)
        else:
            self._opening_card = None
            self._current_player = previous_winner
        self._check()
        return self.observe(self._current_player)

    def next_hand(
        self, *, seed: int | None = None,
        hands: Sequence[Iterable[Card]] | None = None,
    ) -> Observation:
        if not self.done:
            raise ValueError("finish this hand before calling next_hand")
        return self.reset(seed=seed, hands=hands, previous_winner=self.winner,
                          previous_loser=self.loser)

    def legal_actions(self, player_id: int | None = None) -> tuple[Action, ...]:
        """Only the current decision maker can act; finished games return ()."""
        if player_id is not None:
            self._validate_player(player_id)
        if self.done or (player_id is not None and player_id != self._current_player):
            return ()
        hand = self._hands[self._current_player]
        if self._opening_card is not None:
            return (Action.play((self._opening_card,)),)
        combinations = generate_combinations(hand)
        if self._phase == Phase.BOMB_RESPONSE:
            return tuple(Action(ActionKind.PLAY, combo) for combo in combinations
                         if is_bomb_against(combo, self._table)) + (DECLINE_BOMB,)
        if self._table is None:
            return tuple(Action(ActionKind.PLAY, combo) for combo in combinations)
        return tuple(Action(ActionKind.PLAY, combo) for combo in combinations
                     if can_beat(combo, self._table)) + (PASS,)

    def observe(self, player_id: int | None = None) -> Observation:
        """Return an immutable observation. Specify a seat after termination."""
        if player_id is None:
            if self._current_player is None:
                raise ValueError("specify an observer for a terminal hand")
            player_id = self._current_player
        self._validate_player(player_id)
        return Observation(
            player_id=player_id, current_player=self._current_player, phase=self._phase,
            hand=self._hands[player_id], hand_sizes=tuple(map(len, self._hands)),
            active_players=tuple(p for p, hand in enumerate(self._hands) if hand),
            passed_players=tuple(sorted(self._passed)), table=self._table,
            table_owner=self._table_owner, played_cards=tuple(self._played_cards),
            finish_order=self.finish_order, legal_actions=self.legal_actions(player_id),
            history=self.history, pile_index=self._pile_index, dealer=self._dealer,
            opening_card=self._opening_card,
            out_of_turn_bombs=self.config.out_of_turn_bombs,
            allow_passed_bombs=self.config.allow_passed_bombs,
        )

    def payoffs(self) -> tuple[float, ...]:
        """Terminal stake payoffs: each non-loser +1, loser -(n-1); else zero.

        Finishing first is recorded but does not earn more than finishing
        second/third: the source's objective is avoiding last place.
        """
        n = self.config.num_players
        if not self.done:
            return (0.0,) * n
        return tuple(float(-(n - 1) if p == self.loser else 1) for p in range(n))

    def step(self, action: Action, *, player_id: int | None = None) -> StepResult:
        """Apply one normal or interrupt decision. Illegal actions do not mutate.

        PASS locks a player out of ordinary play for the pile. DECLINE_BOMB
        only declines this interrupt window and never marks a player passed.
        """
        if self.done:
            raise IllegalActionError("the hand is over; call reset or next_hand")
        if player_id is not None:
            self._validate_player(player_id)
            if player_id != self._current_player:
                raise IllegalActionError("it is another player's decision")
        if not isinstance(action, Action) or action not in self.legal_actions():
            raise IllegalActionError(f"illegal action in phase {self._phase.value}: {action}")
        actor = self._current_player
        old_phase = self._phase
        history_start = len(self._history)
        if action.kind == ActionKind.DECLINE_BOMB:
            self._emit(EventKind.DECLINE_BOMB, actor, phase=old_phase)
            self._response_queue.pop(0)
            if self._response_queue:
                self._current_player = self._response_queue[0]
            else:
                self._phase = Phase.NORMAL
                self._advance_from(self._table_owner)
        elif action.kind == ActionKind.PASS:
            self._passed.add(actor)
            self._emit(EventKind.PASS, actor)
            self._advance_from(actor)
        else:
            self._play(actor, action, old_phase)
        self._check()
        return StepResult(
            observation=None if self.done else self.observe(),
            rewards=self.payoffs(), terminated=self.done,
            events=tuple(self._history[history_start:]),
        )

    def _play(self, actor: int, action: Action, old_phase: Phase) -> None:
        removing = set(action.cards)
        self._hands[actor] = tuple(c for c in self._hands[actor] if c not in removing)
        self._played_cards.extend(action.cards)
        self._pile_cards.extend(action.cards)
        self._table = action.combination
        self._table_owner = actor
        self._opening_card = None
        self._response_queue.clear()
        self._phase = Phase.NORMAL
        if old_phase == Phase.BOMB_RESPONSE:
            # User-selected exception: a passed player who bombs rejoins.
            self._passed.discard(actor)
        self._emit(EventKind.PLAY, actor, action.cards, old_phase)
        if not self._hands[actor]:
            self._finish_order.append(actor)
            self._passed.discard(actor)
            self._emit(EventKind.FINISH, actor)
            remaining = [p for p, hand in enumerate(self._hands) if hand]
            if len(remaining) == 1:
                self._finish_order.append(remaining[0])
                self._phase = Phase.TERMINAL
                self._current_player = None
                self._emit(EventKind.GAME_OVER, remaining[0], phase=Phase.TERMINAL)
                return

        if self.config.out_of_turn_bombs and is_bomb_target(self._table):
            # Offer even players with no bomb a DECLINE-only decision. Skipping
            # them would reveal which hidden hands contain bombs.
            self._response_queue = [p for p in self._clockwise_after(actor)
                                    if self._hands[p] and (self.config.allow_passed_bombs
                                                          or p not in self._passed)]
            if self._response_queue:
                self._phase = Phase.BOMB_RESPONSE
                self._current_player = self._response_queue[0]
                return
        self._advance_from(actor)

    def _clockwise_after(self, player_id: int) -> tuple[int, ...]:
        n = self.config.num_players
        return tuple((player_id + offset) % n for offset in range(1, n))

    def _advance_from(self, player_id: int) -> None:
        eligible = {p for p, hand in enumerate(self._hands)
                    if hand and p not in self._passed and p != self._table_owner}
        next_player = next((p for p in self._clockwise_after(player_id) if p in eligible), None)
        if next_player is not None:
            self._current_player = next_player
            return
        # Everyone else passed or finished. The last player to play wins the
        # pile; if already out, the next active clockwise seat leads instead.
        owner = self._table_owner
        self._emit(EventKind.PILE_CLEARED, owner)
        self._discarded_cards.extend(self._pile_cards)
        self._pile_cards.clear()
        self._table = None
        self._table_owner = None
        self._passed.clear()
        self._response_queue.clear()
        self._pile_index += 1
        self._phase = Phase.NORMAL
        self._current_player = (owner if self._hands[owner] else
                                next(p for p in self._clockwise_after(owner) if self._hands[p]))

    def _emit(self, kind: EventKind, player_id: int, cards: tuple[Card, ...] = (),
              phase: Phase = Phase.NORMAL) -> None:
        self._history.append(GameEvent(kind, player_id, self._pile_index, cards, phase))

    def snapshot(self) -> GameSnapshot:
        observer = self._current_player if self._current_player is not None else 0
        return GameSnapshot(tuple(self._hands), self._undealt, tuple(self._pile_cards),
                            tuple(self._discarded_cards), self.observe(observer))

    def _check(self) -> None:
        if self.config.check_invariants:
            self.assert_invariants()

    def assert_invariants(self) -> None:
        """Expensive debugging checks; also called every step when configured."""
        locations = [c for hand in self._hands for c in hand] + list(self._undealt)
        locations += self._pile_cards + self._discarded_cards
        assert len(locations) == 52 and set(locations) == set(DECK), "card conservation"
        assert len(self._played_cards) == len(set(self._played_cards)), "a card played twice"
        assert set(self._played_cards) == set(self._pile_cards + self._discarded_cards)
        assert all(hand == tuple(sorted(hand)) for hand in self._hands)
        for player, initial_size in enumerate(self._initial_sizes):
            public_plays = sum(len(e.cards) for e in self._history
                               if e.kind == EventKind.PLAY and e.player_id == player)
            assert initial_size == len(self._hands[player]) + public_plays
        active = {p for p, hand in enumerate(self._hands) if hand}
        assert self._passed <= active
        assert len(self._finish_order) == len(set(self._finish_order))
        assert set(self._finish_order) <= set(range(self.config.num_players))
        if self._table is None:
            assert self._table_owner is None and not self._pile_cards and not self._passed
        else:
            assert self._table_owner is not None
            assert set(self._table.cards) <= set(self._pile_cards)
        if self.done:
            assert len(active) == 1 and self.loser in active
            assert len(self._finish_order) == self.config.num_players
            assert self._current_player is None and not self._response_queue
            assert all(not self._hands[p] for p in self._finish_order[:-1])
            assert sum(self.payoffs()) == 0
        else:
            assert len(active) >= 2 and self._current_player in active
            assert set(self._finish_order) == set(range(self.config.num_players)) - active
            if self._phase == Phase.BOMB_RESPONSE:
                assert self.config.out_of_turn_bombs and is_bomb_target(self._table)
                assert self._response_queue and self._current_player == self._response_queue[0]
                assert len(self._response_queue) == len(set(self._response_queue))
                assert set(self._response_queue) <= active - {self._table_owner}
                if not self.config.allow_passed_bombs:
                    assert not set(self._response_queue) & self._passed
            else:
                assert not self._response_queue and self._current_player not in self._passed
                assert self._current_player != self._table_owner
        if self._opening_card is not None:
            assert not self._history and self._opening_card in self._hands[self._current_player]
