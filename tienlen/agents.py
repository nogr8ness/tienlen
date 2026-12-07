"""Baseline agents. Neither agent is given a Game or privileged snapshot."""

import random
from collections import Counter
from typing import Protocol

from .cards import Card, TWO_RANK
from .models import Action, ActionKind, DECLINE_BOMB, Observation, PASS, Phase
from .rules import CombinationKind, is_bomb_against


class Agent(Protocol):
    def act(self, observation: Observation) -> Action: ...


def _require_decision(observation: Observation) -> None:
    if (observation.player_id != observation.current_player
            or not observation.legal_actions):
        raise ValueError("agent needs a live observation for the acting player")


class FirstLegalAgent:
    """Always choose menu option 1; no strategic scoring or lookahead."""

    def act(self, observation: Observation) -> Action:
        _require_decision(observation)
        return observation.legal_actions[0]


class RandomAgent:
    """Uniform over legal actions, including PASS or DECLINE_BOMB if offered."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def act(self, observation: Observation) -> Action:
        _require_decision(observation)
        return self._rng.choice(observation.legal_actions)


class HeuristicAgent:
    """Deterministic, transparent baseline, not a claim of optimal strategy.

    Finish immediately if possible. Otherwise favor shedding cards while
    preserving same-rank groups and adjacent ranks. Conserve high cards as a
    tie-breaking preference. Normally save an interrupt bomb unless it leaves
    at most two cards or the table owner is nearly out. Against a nearly-out
    opponent, prioritize the strongest single/pair/triple response to deny
    an easy overtake. Only own cards and public counts are consulted.
    """

    @staticmethod
    def _hand_cost(hand: tuple[Card, ...]) -> float:
        counts = Counter(card.rank for card in hand)
        grouped_savings = sum(count - 1 for count in counts.values())
        adjacent = sum(rank + 1 in counts for rank in counts if rank < TWO_RANK - 1)
        return len(hand) - 0.8 * grouped_savings - 0.35 * adjacent

    def act(self, observation: Observation) -> Action:
        _require_decision(observation)
        plays = [a for a in observation.legal_actions if a.kind == ActionKind.PLAY]
        finishing = [a for a in plays if len(a.cards) == len(observation.hand)]
        if finishing:
            return min(finishing, key=lambda a: tuple(c.id for c in a.cards))
        if not plays:
            return DECLINE_BOMB if observation.phase == Phase.BOMB_RESPONSE else PASS

        owner = observation.table_owner
        owner_nearly_out = owner is not None and 0 < observation.hand_sizes[owner] <= 2
        if observation.phase == Phase.BOMB_RESPONSE and not owner_nearly_out:
            useful_bombs = [a for a in plays if len(observation.hand) - len(a.cards) <= 2]
            if not useful_bombs:
                return DECLINE_BOMB
            plays = useful_bombs

        def key(action: Action) -> tuple[int, float, int, tuple[int, ...]]:
            combo = action.combination
            remaining = tuple(c for c in observation.hand if c not in action.cards)
            score = self._hand_cost(remaining)
            if observation.table is not None and is_bomb_against(combo, observation.table):
                score += 0.6  # Modest preference to retain an expensive control resource.
            emergency_strength = 0
            if (owner_nearly_out and combo.kind in (CombinationKind.SINGLE,
                                                    CombinationKind.PAIR,
                                                    CombinationKind.TRIPLE)):
                emergency_strength = -combo.highest.id
            return (emergency_strength, score, combo.highest.id,
                    tuple(c.id for c in combo.cards))

        return min(plays, key=key)
