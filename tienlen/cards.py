"""Immutable cards in Tiến Lên order: 3..A,2 and spades..hearts."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable


class Suit(IntEnum):
    SPADES = 0
    CLUBS = 1
    DIAMONDS = 2
    HEARTS = 3


RANKS = ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2")
SUIT_LETTERS = "SCDH"
SUIT_SYMBOLS = "♠♣♦♥"
TWO_RANK = 12


@dataclass(frozen=True, order=True, slots=True)
class Card:
    """Rank is a zero-based index into RANKS, not the printed face value."""

    rank: int
    suit: Suit

    def __post_init__(self) -> None:
        if type(self.rank) is not int or not 0 <= self.rank < 13:
            raise ValueError("rank must be an integer from 0 (3) to 12 (2)")
        if isinstance(self.suit, bool) or not isinstance(self.suit, (int, Suit)):
            raise ValueError("invalid suit")
        try:
            object.__setattr__(self, "suit", Suit(self.suit))
        except ValueError as exc:
            raise ValueError("suit must be 0..3 or a Suit value") from exc

    @property
    def id(self) -> int:
        """Stable encoding: 3S=0, 3C=1, ..., 2H=51."""
        return self.rank * 4 + int(self.suit)

    @classmethod
    def from_id(cls, card_id: int) -> "Card":
        if type(card_id) is not int or not 0 <= card_id < 52:
            raise ValueError("card ID must be an integer from 0 to 51")
        return cls(card_id // 4, Suit(card_id % 4))

    @classmethod
    def parse(cls, token: str) -> "Card":
        """Read 10S, as, 3♠, etc. T is accepted as an alias for 10."""
        if not isinstance(token, str):
            raise ValueError("a card must be a string such as '10S'")
        token = token.strip().upper().replace("\ufe0f", "")
        if len(token) < 2:
            raise ValueError(f"invalid card: {token!r}")
        rank = "10" if token[:-1] == "T" else token[:-1]
        suit = token[-1]
        if rank not in RANKS or suit not in SUIT_LETTERS + SUIT_SYMBOLS:
            raise ValueError(f"invalid card: {token!r}; use e.g. '3S' or '10H'")
        suit_index = (SUIT_LETTERS.index(suit) if suit in SUIT_LETTERS
                      else SUIT_SYMBOLS.index(suit))
        return cls(RANKS.index(rank), Suit(suit_index))

    def __str__(self) -> str:
        return RANKS[self.rank] + SUIT_LETTERS[self.suit]


DECK = tuple(Card.from_id(i) for i in range(52))


def canonical_cards(cards: Iterable[Card]) -> tuple[Card, ...]:
    """Validate uniqueness and return a sorted, immutable hand."""
    result = tuple(cards)
    if any(not isinstance(card, Card) for card in result):
        raise ValueError("expected Card objects; use Card.parse or parse_cards")
    if len(set(result)) != len(result):
        raise ValueError("duplicate cards are not allowed")
    return tuple(sorted(result))


def parse_cards(text: str) -> tuple[Card, ...]:
    return canonical_cards(Card.parse(token) for token in text.replace(",", " ").split())


def format_cards(cards: Iterable[Card]) -> str:
    return " ".join(str(card) for card in cards)
