"""Run with python -m tienlen; PyTorch is optional for neural agents."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .agents import FirstLegalAgent, HeuristicAgent, RandomAgent
from .cards import format_cards
from .game import Game
from .models import GameConfig
from .simulation import evaluate, run_game


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tiến Lên simulator (Wikipedia core rules)")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("play", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
        command.add_argument("--cards-per-player", type=int, default=13)
        command.add_argument("--agents", nargs="+", choices=("random", "heuristic", "first", "neural", "human")
                             if name == "play" else ("random", "heuristic", "first", "neural"))
        checkpoints = command.add_mutually_exclusive_group()
        checkpoints.add_argument("--checkpoint", type=Path, help="trained checkpoint shared by neural seats")
        checkpoints.add_argument("--checkpoints", type=Path, nargs="+",
                                 help="one checkpoint per neural entry in --agents, in order")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--check", action="store_true", help="check invariants after every decision")
    play = commands.choices["play"]
    play.add_argument("--trace", action="store_true", help="print the full public event history")
    play.add_argument("--show-hands", action="store_true", help="print privileged initial hands for debugging")
    evaluation = commands.choices["evaluate"]
    evaluation.add_argument("--games", type=int, default=100)
    evaluation.add_argument("--no-rotate", action="store_true")
    evaluation.add_argument("--payoff-objective", choices=("avoid-last", "first"),
                            help="score all agents consistently; defaults to first if any checkpoint targets first")
    evaluation.add_argument("--json", type=Path, help="write machine-readable evaluation results")
    args = parser.parse_args(argv)
    names = args.agents or ["heuristic"] + ["random"] * (args.players - 1)
    if len(names) != args.players:
        parser.error("--agents must contain exactly one name per player")
    if names.count("human") > 1:
        parser.error("only one human seat is supported on a shared terminal")
    if "human" in names and args.show_hands:
        parser.error("--show-hands is for automated debugging and cannot be used with human play")
    if "neural" in names:
        if args.checkpoint is None and args.checkpoints is None:
            parser.error("neural agents require --checkpoint PATH or --checkpoints PATH ...")
        if args.checkpoints is not None and len(args.checkpoints) != names.count("neural"):
            parser.error("--checkpoints must contain one path per neural entry in --agents")
    elif args.checkpoint is not None or args.checkpoints is not None:
        parser.error("--checkpoint requires at least one neural agent in --agents")
    try:
        config = GameConfig(args.players, args.cards_per_player, check_invariants=args.check)
        neural_agents = {}
        metadata = {}
        if "neural" in names:
            try:
                import torch
                from .neural import NeuralAgent, load_checkpoint
            except ImportError:
                parser.error("neural agents require PyTorch; install with python -m pip install -r requirements-rl.txt")
            torch.set_num_threads(1)
            paths = iter(args.checkpoints or [args.checkpoint] * names.count("neural"))
            loaded = {}
            for identity, name in enumerate(names):
                if name != "neural":
                    continue
                path = next(paths)
                if path not in loaded:
                    model, checkpoint = load_checkpoint(path)
                    model.eval()
                    loaded[path] = (NeuralAgent(model), checkpoint)
                agent, checkpoint = loaded[path]
                neural_agents[identity] = agent
                metadata[f"neural_{identity}"] = {
                    "checkpoint": str(path), "training_episodes": checkpoint["episode"],
                    "training_seed": checkpoint["config"]["seed"],
                    "training_objective": checkpoint["config"].get("objective", "avoid-last"),
                }
                print(f"neural_{identity}: {path}")
        if args.command == "evaluate":
            payoff_objective = args.payoff_objective or (
                "first" if any(m["training_objective"] == "first" for m in metadata.values()) else "avoid-last")
            for label, info in metadata.items():
                training_start = info["training_seed"]
                if args.seed < training_start + info["training_episodes"] and args.seed + args.games > training_start:
                    parser.error(f"evaluation deal seeds overlap checkpoint training seeds for {label}; choose a fresh --seed (e.g. 1000000)")
            report = evaluate(names, num_games=args.games, seed=args.seed,
                              cards_per_player=args.cards_per_player,
                              rotate_seats=not args.no_rotate, check_invariants=args.check,
                              neural_agents=neural_agents, payoff_objective=payoff_objective)
            if payoff_objective == "first":
                print("Payoff for all agents: +1 first, -0.33 otherwise.")
            print(f"{report.games} independent hands; {report.num_players} players; seed={report.seed}")
            print(f"Seat rotation: {report.rotate_seats}; mean decisions: {report.mean_decisions:.1f}")
            print(f"{'Agent':<16} {'First':>8} {'Avoid last':>12} {'Mean place':>12} {'Payoff':>9}")
            for stat in report.agents:
                print(f"{stat.label:<16} {stat.first_place_rate:>7.1%} {stat.avoid_last_rate:>11.1%} "
                      f"{stat.mean_placement:>12.3f} {stat.mean_payoff:>9.3f}")
            if args.json is not None:
                data = asdict(report)
                data["payoff_objective"] = payoff_objective
                if metadata:
                    data.update(neural_checkpoints=metadata, policy="greedy")
                    if args.checkpoint is not None:
                        data.update(checkpoint=str(args.checkpoint),
                                    training_episodes=next(iter(metadata.values()))["training_episodes"])
                args.json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        else:
            if "human" in names:
                from .human import HumanAgent, QuitGame, run_interactive
                print("Human game: enter a numbered legal move; q or Ctrl+C quits.")
                print("Seats: " + ", ".join(f"{i}: {name}" for i, name in enumerate(names)))
            game = Game(config, seed=args.seed)
            if args.show_hands:
                for seat, hand in enumerate(game.snapshot().hands):
                    print(f"Seat {seat} ({names[seat]}): {format_cards(hand)}")
            agents = [HumanAgent() if name == "human" else
                      FirstLegalAgent() if name == "first" else
                      neural_agents[seat] if name == "neural" else
                      HeuristicAgent() if name == "heuristic" else RandomAgent(args.seed + 100 + seat)
                      for seat, name in enumerate(names)]
            if "human" in names:
                try:
                    result = run_interactive(game, agents)
                except (QuitGame, KeyboardInterrupt):
                    print("\nGame cancelled; no final result recorded.")
                    return 0
            else:
                result = run_game(game, agents)
            if args.trace and "human" not in names:
                for event in game.history:
                    print(f"pile={event.pile_index} seat={event.player_id} "
                          f"phase={event.phase.value} {event.kind.value} {format_cards(event.cards)}".rstrip())
            print("Finish order (first out to loser):", result.finish_order)
            print("Payoffs by seat:", result.payoffs)
            print(f"Decisions: {result.decisions}; plays: {result.plays}; "
                  f"passes: {result.passes}; bomb declines: {result.bomb_declines}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
