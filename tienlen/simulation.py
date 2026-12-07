"""Reproducible complete-game and seat-balanced baseline evaluation helpers."""

from dataclasses import dataclass
from typing import Mapping, Sequence

from .agents import Agent, FirstLegalAgent, HeuristicAgent, RandomAgent
from .game import Game
from .models import EventKind, GameConfig


@dataclass(frozen=True, slots=True)
class GameResult:
    finish_order: tuple[int, ...]
    payoffs: tuple[float, ...]
    decisions: int
    plays: int
    passes: int
    bomb_declines: int


def run_game(game: Game, agents: Sequence[Agent], *, max_decisions: int = 10000) -> GameResult:
    """Run the current hand to completion; never auto-reset the game.

    The limit applies to decisions made by this call and is a diagnostic
    guard. Reaching it raises rather than returning a truncated outcome.
    Result counts describe the entire hand, including any manual steps taken
    before this call; rerunning an already-finished hand returns the same result.
    """
    if len(agents) != game.config.num_players:
        raise ValueError("provide exactly one agent per seat")
    if type(max_decisions) is not int or max_decisions < 1:
        raise ValueError("max_decisions must be a positive integer")
    decisions = 0
    while not game.done:
        if decisions >= max_decisions:
            raise RuntimeError("decision limit exceeded; game did not finish")
        observation = game.observe()
        action = agents[observation.player_id].act(observation)
        game.step(action, player_id=observation.player_id)
        decisions += 1
    plays = sum(event.kind == EventKind.PLAY for event in game.history)
    passes = sum(event.kind == EventKind.PASS for event in game.history)
    declines = sum(event.kind == EventKind.DECLINE_BOMB for event in game.history)
    return GameResult(game.finish_order, game.payoffs(), plays + passes + declines,
                      plays, passes, declines)


@dataclass(frozen=True, slots=True)
class AgentStats:
    label: str
    games: int
    first_place_rate: float
    avoid_last_rate: float
    mean_placement: float
    mean_payoff: float
    placement_counts: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    seed: int
    num_players: int
    cards_per_player: int
    games: int
    rotate_seats: bool
    mean_decisions: float
    agents: tuple[AgentStats, ...]


def evaluate(
    agent_names: Sequence[str], *, num_games: int = 100, seed: int = 0,
    cards_per_player: int = 13, rotate_seats: bool = True,
    check_invariants: bool = False,
    neural_agent: Agent | None = None,
    neural_agents: Mapping[int, Agent] | None = None,
    payoff_objective: str = "avoid-last",
) -> EvaluationReport:
    """Evaluate agent identities, rotating their seats on successive games.

    Full n-game blocks give each identity every seat once. Each deal uses
    seed + game_index. Agent RNGs have separate reproducible streams.
    These are independent hands, not successive hands of a match.
    neural_agent shares one policy across neural identities; neural_agents maps
    original lineup indices to individual policies that follow seat rotation.
    """
    if type(num_games) is not int or num_games < 1:
        raise ValueError("num_games must be a positive integer")
    if payoff_objective not in ("avoid-last", "first"):
        raise ValueError("payoff_objective must be 'avoid-last' or 'first'")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(rotate_seats) is not bool:
        raise ValueError("rotate_seats must be bool")
    names = tuple(agent_names)
    if any(name not in ("random", "heuristic", "first", "neural") for name in names):
        raise ValueError("agents must be 'random', 'heuristic', 'first', or 'neural'")
    if neural_agent is not None and neural_agents is not None:
        raise ValueError("provide neural_agent or neural_agents, not both")
    models = dict(neural_agents or {})
    if neural_agent is not None:
        models = {i: neural_agent for i, name in enumerate(names) if name == "neural"}
    expected = {i for i, name in enumerate(names) if name == "neural"}
    if set(models) != expected or any(agent is None for agent in models.values()):
        raise ValueError("neural_agents must map each neural identity index to an agent")
    n = len(names)
    config = GameConfig(n, cards_per_player, check_invariants=check_invariants)
    counts = [[0] * n for _ in names]
    payoffs = [0.0] * n
    total_decisions = 0
    for index in range(num_games):
        game = Game(config, seed=seed + index)
        identities = [(seat + index) % n if rotate_seats else seat for seat in range(n)]
        seated_agents = [
            RandomAgent(seed + 1_000_003 * (index + 1) + 97 * identity)
            if names[identity] == "random" else
            FirstLegalAgent() if names[identity] == "first" else
            models[identity] if names[identity] == "neural" else HeuristicAgent()
            for identity in identities
        ]
        result = run_game(game, seated_agents)
        total_decisions += result.decisions
        for placement, seat in enumerate(result.finish_order):
            identity = identities[seat]
            counts[identity][placement] += 1
            payoffs[identity] += ((1.0 if placement == 0 else -0.33)
                                 if payoff_objective == "first" else result.payoffs[seat])
    stats = tuple(
        AgentStats(
            label=f"{name}_{identity}", games=num_games,
            first_place_rate=counts[identity][0] / num_games,
            avoid_last_rate=1 - counts[identity][-1] / num_games,
            mean_placement=sum((place + 1) * count for place, count in enumerate(counts[identity])) / num_games,
            mean_payoff=payoffs[identity] / num_games,
            placement_counts=tuple(counts[identity]),
        ) for identity, name in enumerate(names)
    )
    return EvaluationReport(seed, n, cards_per_player, num_games, rotate_seats,
                            total_decisions / num_games, stats)
