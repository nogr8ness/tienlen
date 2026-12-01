"""Immutable configuration, actions, observations, and transition records."""

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .cards import Card
from .rules import Combination


@dataclass(frozen=True, slots=True)
class GameConfig:
    num_players: int = 2
    cards_per_player: int = 13
    out_of_turn_bombs: bool = True
    allow_passed_bombs: bool = True
    check_invariants: bool = False

    def __post_init__(self) -> None:
        if type(self.num_players) is not int or not 2 <= self.num_players <= 4:
            raise ValueError("num_players must be 2, 3, or 4 (one deck)")
        if (type(self.cards_per_player) is not int
                or not 1 <= self.cards_per_player <= 52 // self.num_players):
            raise ValueError("cards_per_player must be positive and fit in one deck")
        for name in ("out_of_turn_bombs", "allow_passed_bombs", "check_invariants"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")


class Phase(str, Enum):
    NORMAL = "normal"
    BOMB_RESPONSE = "bomb_response"
    TERMINAL = "terminal"


class ActionKind(str, Enum):
    PLAY = "play"
    PASS = "pass"
    DECLINE_BOMB = "decline_bomb"


@dataclass(frozen=True, slots=True)
class Action:
    kind: ActionKind
    combination: Combination | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ActionKind):
            raise ValueError("kind must be an ActionKind")
        if self.kind == ActionKind.PLAY:
            if not isinstance(self.combination, Combination):
                raise ValueError("a play requires a valid Combination")
        elif self.combination is not None:
            raise ValueError("passing/declining cannot contain cards")

    @classmethod
    def play(cls, cards: Iterable[Card]) -> "Action":
        return cls(ActionKind.PLAY, Combination(tuple(cards)))

    @property
    def cards(self) -> tuple[Card, ...]:
        return self.combination.cards if self.combination is not None else ()

    def __str__(self) -> str:
        return str(self.combination) if self.combination is not None else self.kind.value


PASS = Action(ActionKind.PASS)
DECLINE_BOMB = Action(ActionKind.DECLINE_BOMB)


class EventKind(str, Enum):
    PLAY = "play"
    PASS = "pass"
    DECLINE_BOMB = "decline_bomb"
    FINISH = "finish"
    PILE_CLEARED = "pile_cleared"
    GAME_OVER = "game_over"


@dataclass(frozen=True, slots=True)
class GameEvent:
    kind: EventKind
    player_id: int
    pile_index: int
    cards: tuple[Card, ...] = ()
    phase: Phase = Phase.NORMAL


@dataclass(frozen=True, slots=True)
class Observation:
    """A player's information only: no opponents' hands or undealt cards.

    player_id is the observer; current_player is the next decision maker,
    including during interrupt windows. Non-acting observers get no actions.
    """

    player_id: int
    current_player: int | None
    phase: Phase
    hand: tuple[Card, ...]
    hand_sizes: tuple[int, ...]
    active_players: tuple[int, ...]
    passed_players: tuple[int, ...]
    table: Combination | None
    table_owner: int | None
    played_cards: tuple[Card, ...]
    finish_order: tuple[int, ...]
    legal_actions: tuple[Action, ...]
    history: tuple[GameEvent, ...]
    pile_index: int
    dealer: int
    opening_card: Card | None
    out_of_turn_bombs: bool
    allow_passed_bombs: bool


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: Observation | None
    rewards: tuple[float, ...]
    terminated: bool
    events: tuple[GameEvent, ...]


@dataclass(frozen=True, slots=True)
class GameSnapshot:
    """Privileged debugging state. Never pass this to an agent."""

    hands: tuple[tuple[Card, ...], ...]
    undealt: tuple[Card, ...]
    pile_cards: tuple[Card, ...]
    discarded_cards: tuple[Card, ...]
    observation: Observation
