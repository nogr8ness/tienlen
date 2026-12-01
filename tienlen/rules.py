"""Combination recognition, exhaustive generation, and comparison.

Only Wikipedia's core single-deck rules are implemented, not its VC variant.
"""

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from itertools import combinations, product
from typing import Iterable

from .cards import Card, TWO_RANK, canonical_cards, format_cards


class CombinationKind(str, Enum):
    SINGLE = "single"
    PAIR = "pair"
    TRIPLE = "triple"
    QUARTET = "quartet"
    STRAIGHT = "straight"
    DOUBLE_SEQUENCE = "double_sequence"


def _classify(cards: tuple[Card, ...]) -> CombinationKind:
    counts = Counter(card.rank for card in cards)
    size = len(cards)
    if len(counts) == 1 and 1 <= size <= 4:
        return (CombinationKind.SINGLE, CombinationKind.PAIR,
                CombinationKind.TRIPLE, CombinationKind.QUARTET)[size - 1]
    ranks = sorted(counts)
    consecutive = bool(ranks) and ranks == list(range(ranks[0], ranks[-1] + 1))
    if consecutive and TWO_RANK not in counts:
        if size >= 3 and all(count == 1 for count in counts.values()):
            return CombinationKind.STRAIGHT
        if len(counts) >= 3 and all(count == 2 for count in counts.values()):
            return CombinationKind.DOUBLE_SEQUENCE
    raise ValueError("cards do not form a legal core-rule combination")


@dataclass(frozen=True, slots=True)
class Combination:
    cards: tuple[Card, ...]
    kind: CombinationKind = field(init=False)

    def __post_init__(self) -> None:
        cards = canonical_cards(self.cards)
        object.__setattr__(self, "cards", cards)
        object.__setattr__(self, "kind", _classify(cards))

    @property
    def highest(self) -> Card:
        return self.cards[-1]

    def __len__(self) -> int:
        return len(self.cards)

    def __str__(self) -> str:
        return f"{self.kind.value}: {format_cards(self.cards)}"


def is_bomb_target(target: Combination) -> bool:
    return target.kind in (CombinationKind.SINGLE, CombinationKind.PAIR,
                           CombinationKind.TRIPLE) and target.highest.rank == TWO_RANK


def is_bomb_against(candidate: Combination, target: Combination) -> bool:
    """Only the special cross-type response to one, two, or three 2s."""
    if not is_bomb_target(target):
        return False
    number_of_twos = len(target)
    if candidate.kind == CombinationKind.QUARTET:
        return number_of_twos <= 2
    return (candidate.kind == CombinationKind.DOUBLE_SEQUENCE
            and len(candidate) // 2 >= number_of_twos + 2)


def can_beat(candidate: Combination, target: Combination) -> bool:
    # Equal length is required for both kinds of sequence. A bomb changes the
    # table's type; it does not create a permanent "bomb hierarchy".
    if candidate.kind == target.kind and len(candidate) == len(target):
        return candidate.highest > target.highest
    return is_bomb_against(candidate, target)


def generate_combinations(hand: Iterable[Card]) -> tuple[Combination, ...]:
    """Every legal combination, including every distinct choice of suits.

    Generate by rank structure instead of scanning all 2**n subsets. Results
    have a deterministic ordering and a bounded cache for repeated queries.
    """
    return _generate(canonical_cards(hand))


@lru_cache(maxsize=512)
def _generate(hand: tuple[Card, ...]) -> tuple[Combination, ...]:
    groups = {rank: tuple(c for c in hand if c.rank == rank) for rank in range(13)}
    found: list[Combination] = []
    for group in groups.values():
        for size in range(1, len(group) + 1):
            found.extend(Combination(cards) for cards in combinations(group, size))

    # Twos are excluded from single and double sequences alike.
    for multiplicity, minimum_ranks in ((1, 3), (2, 3)):
        for start in range(TWO_RANK):
            choices = []
            for end in range(start, TWO_RANK):
                if len(groups[end]) < multiplicity:
                    break
                choices.append(tuple(combinations(groups[end], multiplicity)))
                if end - start + 1 >= minimum_ranks:
                    for selection in product(*choices):
                        found.append(Combination(tuple(c for group in selection for c in group)))

    return tuple(sorted(found, key=lambda combo: (
        len(combo), combo.kind.value, tuple(c.id for c in combo.cards))))
