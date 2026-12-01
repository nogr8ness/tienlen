"""Four-player Monte Carlo REINFORCE training and held-out evaluation.

Run python -m tienlen.rl --help. The simulator and baseline modules are unchanged.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.distributions import Categorical

from .agents import HeuristicAgent, RandomAgent
from .game import Game
from .models import GameConfig
from .neural import FEATURE_DIM, LegalActionScorer, NeuralAgent, encode_actions, load_checkpoint
from .simulation import run_game


def opponents(name, seed):
    return [HeuristicAgent() if name == "heuristic" or (name == "mixed" and i % 2 == 0)
            else RandomAgent(seed + 97 * i) for i in range(3)]


def save_checkpoint(path, model, optimizer, episode, baseline, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"version": 1, "feature_dim": FEATURE_DIM,
                "hidden_size": model.hidden_size, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "episode": episode,
                "baseline": baseline, "config": config,
                "torch_rng": torch.get_rng_state()}, temporary)
    temporary.replace(path)


def train(args):
    output = Path(args.output)
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError("output directory is not empty; use --resume or a new --output")
    torch.manual_seed(args.seed)
    config = {key: getattr(args, key) for key in
              ("seed", "opponents", "learning_rate", "entropy", "hidden_size")}
    start, baseline = 0, 0.0
    if args.resume:
        model, saved = load_checkpoint(args.resume)
        config = saved["config"]
        start, baseline = saved["episode"], saved["baseline"]
    else:
        model = LegalActionScorer(args.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
    model.train()
    output.mkdir(parents=True, exist_ok=True)
    for episode in range(start, start + args.episodes):
        seat = episode % 4
        game = Game(GameConfig(4, check_invariants=args.check), seed=config["seed"] + episode)
        agents = opponents(config["opponents"], config["seed"] + 1_000_003 * (episode + 1))
        agents.insert(seat, None)
        log_probs, entropies = [], []
        decisions = 0
        while not game.done:
            if decisions >= 10000:
                raise RuntimeError("training game exceeded decision limit")
            observation = game.observe()
            if observation.player_id == seat:
                distribution = Categorical(logits=model(encode_actions(observation)))
                index = distribution.sample()
                action = observation.legal_actions[index.item()]
                log_probs.append(distribution.log_prob(index))
                entropies.append(distribution.entropy())
            else:
                action = agents[observation.player_id].act(observation)
            game.step(action, player_id=observation.player_id)
            decisions += 1
        reward = game.payoffs()[seat]
        # Undiscounted terminal return; sum decisions to preserve the episodic
        # policy-gradient objective. Baseline uses only PREVIOUS episodes.
        loss = -(reward - baseline) * torch.stack(log_probs).sum()
        loss -= config["entropy"] * torch.stack(entropies).sum()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        baseline = 0.95 * baseline + 0.05 * reward
        record = {"episode": episode + 1, "reward": reward, "last": game.loser == seat,
                  "loss": loss.item(), "baseline": baseline, "decisions": len(log_probs)}
        with (output / "training.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if (episode + 1) % args.checkpoint_every == 0 or episode + 1 == start + args.episodes:
            save_checkpoint(output / f"episode_{episode + 1:07d}.pt", model, optimizer,
                            episode + 1, baseline, config)
            save_checkpoint(output / "latest.pt", model, optimizer, episode + 1, baseline, config)
            print(json.dumps(record), flush=True)
    return model


def wilson(successes, total):
    p, z = successes / total, 1.96
    center = (p + z*z / (2*total)) / (1 + z*z/total)
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1+z*z/total)
    return [center - radius, center + radius]


def evaluate(model, games=1000, seed=1_000_000, check=False):
    if games < 1:
        raise ValueError("games must be positive")
    model.eval()
    reports = []
    for opposition in ("random", "heuristic", "mixed"):
        for candidate in ("neural", "random", "heuristic"):
            placements = [0] * 4
            for index in range(games):
                seat = index % 4
                rng_seed = seed + 1_000_003 * (index + 1)
                agent = (NeuralAgent(model) if candidate == "neural" else
                         HeuristicAgent() if candidate == "heuristic" else RandomAgent(rng_seed + 499))
                agents = opponents(opposition, rng_seed)
                agents.insert(seat, agent)
                result = run_game(Game(GameConfig(4, check_invariants=check), seed=seed + index), agents)
                placements[result.finish_order.index(seat)] += 1
            last = placements[-1] / games
            reports.append({"candidate": candidate, "opponents": opposition, "games": games,
                            "last_place_rate": last, "last_place_95pct_wilson": wilson(placements[-1], games),
                            "avoid_last_rate": 1-last, "first_place_rate": placements[0]/games,
                            "mean_payoff": 1-4*last, "placement_counts": placements,
                            "mean_placement": sum((i+1)*n for i, n in enumerate(placements))/games})
    return {"seed": seed, "games_per_matchup": games, "policy": "greedy", "reports": reports}


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--episodes", type=positive, default=10000, help="additional episodes on resume")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--opponents", choices=("random", "heuristic", "mixed"), default="mixed")
    training.add_argument("--learning-rate", type=float, default=0.0003)
    training.add_argument("--entropy", type=float, default=0.01)
    training.add_argument("--hidden-size", type=positive, default=128)
    training.add_argument("--checkpoint-every", type=positive, default=500)
    training.add_argument("--output", default="runs/mc_seed42")
    training.add_argument("--resume")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("checkpoint")
    evaluation.add_argument("--games", type=positive, default=1000)
    evaluation.add_argument("--seed", type=int, default=1000000)
    evaluation.add_argument("--json", default="runs/evaluation.json")
    for command in (training, evaluation):
        command.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.entropy) or args.entropy < 0:
            parser.error("learning rate must be positive and entropy nonnegative; both must be finite")
        train(args)
    else:
        model, saved = load_checkpoint(args.checkpoint)
        training_start = saved["config"]["seed"]
        if args.seed < training_start + saved["episode"] and args.seed + args.games > training_start:
            parser.error("evaluation deal seeds overlap checkpoint training seeds")
        report = evaluate(model, args.games, args.seed, args.check)
        report.update(checkpoint=str(args.checkpoint), training_episodes=saved["episode"])
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
