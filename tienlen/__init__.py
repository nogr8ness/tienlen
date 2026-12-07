"""Dependency-free Tiến Lên simulator and baseline opponents."""

from .agents import Agent, FirstLegalAgent, HeuristicAgent, RandomAgent
from .cards import Card, DECK, RANKS, Suit, format_cards, parse_cards
from .game import Game, IllegalActionError
from .models import (
    Action, ActionKind, DECLINE_BOMB, EventKind, GameConfig, GameEvent,
    GameSnapshot, Observation, PASS, Phase, StepResult,
)
from .rules import (
    Combination, CombinationKind, can_beat, generate_combinations,
    is_bomb_against, is_bomb_target,
)
from .simulation import AgentStats, EvaluationReport, GameResult, evaluate, run_game

__all__ = [
    "FirstLegalAgent",
    "Action", "ActionKind", "Agent", "AgentStats", "Card", "Combination", "CombinationKind",
    "DECLINE_BOMB", "DECK", "EvaluationReport", "EventKind", "Game", "GameConfig",
    "GameEvent", "GameResult", "GameSnapshot", "HeuristicAgent", "IllegalActionError",
    "Observation", "PASS", "Phase", "RANKS", "RandomAgent", "StepResult", "Suit",
    "can_beat", "evaluate", "format_cards", "generate_combinations", "is_bomb_against",
    "is_bomb_target", "parse_cards", "run_game",
]
