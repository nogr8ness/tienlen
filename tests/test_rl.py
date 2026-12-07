"""Optional RL tests; the original suite still runs without PyTorch."""
import argparse
import contextlib
import io
import json
import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from tienlen import Game, GameConfig
    from tienlen.models import Phase
    from tienlen.neural import FEATURE_DIM, LegalActionScorer, NeuralAgent, encode_actions, load_checkpoint
    from tienlen.rl import evaluate, train


@unittest.skipUnless(HAS_TORCH, "optional PyTorch dependency is not installed")
class RLTests(unittest.TestCase):
    def test_first_payoff_evaluation(self):
        from tienlen.simulation import evaluate as lineup_evaluate
        report = evaluate(LegalActionScorer(16), games=4, seed=10000, payoff_objective="first")
        for row in report["reports"]:
            self.assertAlmostEqual(row["mean_payoff"], 1.33 * row["first_place_rate"] - 0.33)
        report = lineup_evaluate(["heuristic", "first", "random", "first"],
                                 num_games=4, payoff_objective="first")
        for row in report.agents:
            self.assertAlmostEqual(row.mean_payoff, 1.33 * row.first_place_rate - 0.33)
        self.assertAlmostEqual(sum(row.mean_payoff for row in report.agents), 0.01)

    def test_first_objective_and_resume(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            args = self.args(root / "full", episodes=4)
            args.objective = "first"
            full = train(args)
            args.output = root / "split"
            args.episodes = 2
            train(args)
            args.resume = root / "split/latest.pt"
            args.objective = "avoid-last"  # Saved objective must take precedence.
            resumed = train(args)
            for a, b in zip(full.parameters(), resumed.parameters()):
                self.assertTrue(torch.equal(a, b))
            _, saved = load_checkpoint(args.resume)
            self.assertEqual(saved["config"]["objective"], "first")
            rows = [json.loads(x) for x in (root / "split/training.jsonl").read_text().splitlines()]
            for row in rows:
                self.assertEqual(row["reward"], 1.0 if row["first"] else -0.33)
                self.assertEqual(row["objective"], "first")

    def test_legacy_checkpoint_defaults_to_avoid_last(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            train(self.args(root, episodes=1))
            path = root / "latest.pt"
            saved = torch.load(path, weights_only=True)
            saved["config"].pop("objective")
            torch.save(saved, path)
            args = self.args(root, episodes=1, resume=path)
            args.objective = "first"
            train(args)
            _, saved = load_checkpoint(path)
            self.assertEqual(saved["config"]["objective"], "avoid-last")
            row = json.loads((root / "training.jsonl").read_text().splitlines()[-1])
            self.assertEqual(row["reward"], -3.0 if row["last"] else 1.0)

    def test_pool_sampling_and_frozen_resume(self):
        from tienlen.rl import pool_opponents, frozen_opponent
        marker = object()
        lineups = [pool_opponents(i, marker)[1] for i in range(80)]
        self.assertEqual(lineups, [pool_opponents(i, marker)[1] for i in range(80)])
        for slot in range(3):
            self.assertEqual({row[slot] for row in lineups}, {"random", "heuristic", "first", "neural"})
        self.assertNotIn("neural", pool_opponents(1)[1])
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            train(self.args(root / "opponent", episodes=1))
            path = root / "opponent/latest.pt"
            original, _ = load_checkpoint(path)
            args = self.args(root / "full", episodes=4)
            args.opponents = "pool"
            args.opponent_checkpoint = path
            full = train(args)
            args.output = root / "split"
            args.episodes = 2
            train(args)
            path.rename(root / "moved.pt")  # Resume must not need the external file.
            args.resume = root / "split/latest.pt"
            args.opponent_checkpoint = None
            resumed = train(args)
            for a, b in zip(full.parameters(), resumed.parameters()):
                self.assertTrue(torch.equal(a, b))
            _, saved = load_checkpoint(args.resume)
            frozen = frozen_opponent(saved["config"])
            for a, b in zip(original.parameters(), frozen.model.parameters()):
                self.assertTrue(torch.equal(a, b))
                self.assertFalse(b.requires_grad)
            records = [json.loads(line) for line in (root / "split/training.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 4)
            for i, record in enumerate(records):
                self.assertEqual(record["lineup"][i % 4], "learner")
            args = self.args(root / "baselines", episodes=1)
            args.opponents = "pool"
            train(args)

    def test_training_against_first_legal(self):
        from tienlen import FirstLegalAgent
        from tienlen.rl import opponents
        self.assertTrue(all(isinstance(a, FirstLegalAgent) for a in opponents("first", 42)))
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, episodes=2)
            args.opponents = "first"
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)
            _, saved = load_checkpoint(Path(directory) / "latest.pt")
            self.assertEqual(saved["config"]["opponents"], "first")
            self.assertEqual(saved["episode"], 2)

    def test_variable_player_encoding_and_games(self):
        from tienlen.models import ActionKind
        from tienlen.rules import CombinationKind

        def bits(cards):
            return [float(any(c.id == i for c in cards)) for i in range(52)]

        agent = NeuralAgent(LegalActionScorer(16))
        for n in (2, 3, 4):
            game = Game(GameConfig(n, check_invariants=True), seed=12)
            while not game.done:
                o = game.observe()
                features = encode_actions(o)
                self.assertEqual(features.shape[1], FEATURE_DIM)
                self.assertEqual(features[:, 156 + n * 4:172].count_nonzero().item(), 0)
                if n == 4:
                    # Independent reconstruction of the original checkpoint encoding.
                    state = bits(o.hand) + bits(o.played_cards) + bits(o.table.cards if o.table else ())
                    for offset in range(4):
                        seat = (o.player_id + offset) % 4
                        state += [o.hand_sizes[seat] / 13, float(seat in o.active_players),
                                  float(seat in o.passed_players), float(seat == o.table_owner)]
                    state += [float(o.phase == Phase.BOMB_RESPONSE)]
                    rows = [state + bits(a.cards) + [float(a.kind == k) for k in ActionKind]
                            + [float(a.combination is not None and a.combination.kind == k)
                               for k in CombinationKind] + [len(a.cards) / 13] for a in o.legal_actions]
                    self.assertTrue(torch.equal(features, torch.tensor(rows)))
                game.step(agent.act(o))
            self.assertEqual(len(game.finish_order), n)

    def test_two_player_checkpoint_cli(self):
        from tienlen.__main__ import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                train(self.args(root, episodes=1))  # Existing four-player checkpoint.
                common = ["--players", "2", "--agents", "neural", "heuristic",
                          "--checkpoint", str(root / "latest.pt"), "--seed", "10000", "--check"]
                self.assertEqual(main(["play", *common, "--trace"]), 0)
                self.assertEqual(main(["evaluate", *common, "--games", "4",
                                       "--json", str(root / "duel.json")]), 0)
            report = json.loads((root / "duel.json").read_text())
            self.assertEqual(report["num_players"], 2)
            for row in report["agents"]:
                self.assertEqual(row["first_place_rate"], row["avoid_last_rate"])
                self.assertEqual(sum(row["placement_counts"]), 4)

    def test_distinct_checkpoints_cli_and_rotation(self):
        from tienlen.__main__ import main
        from tienlen import HeuristicAgent, RandomAgent, run_game

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "a/latest.pt", root / "b/latest.pt"]
            for index, path in enumerate(paths):
                args = self.args(path.parent, episodes=1)
                args.seed = 70 + 100 * index
                with contextlib.redirect_stdout(io.StringIO()):
                    train(args)
            common = ["--players", "4", "--agents", "neural", "heuristic", "neural", "random",
                      "--checkpoints", *map(str, paths), "--seed", "10000", "--check"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["play", *common, "--trace"]), 0)
            for rotate in (True, False):
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["evaluate", *common, "--games", "4", "--json", str(root / "report.json"),
                          *([] if rotate else ["--no-rotate"])])
                data = json.loads((root / "report.json").read_text())
                self.assertEqual(data["neural_checkpoints"]["neural_2"]["checkpoint"], str(paths[1]))
                models = {i: NeuralAgent(load_checkpoint(p)[0]) for i, p in zip((0, 2), paths)}
                counts = [[0] * 4 for _ in range(4)]
                for index in range(4):
                    identities = [(seat + index) % 4 if rotate else seat for seat in range(4)]
                    agents = [models[i] if i in models else HeuristicAgent() if i == 1 else
                              RandomAgent(10000 + 1_000_003 * (index + 1) + 97 * i) for i in identities]
                    result = run_game(Game(GameConfig(4), seed=10000 + index), agents)
                    for place, seat in enumerate(result.finish_order):
                        counts[identities[seat]][place] += 1
                self.assertEqual([row["placement_counts"] for row in data["agents"]], counts)
            # The second model's training range must also be checked.
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                main(["evaluate", *common, "--seed", "170"])

    def setUp(self):
        torch.set_num_threads(1)

    def args(self, output, episodes=2, resume=None):
        return argparse.Namespace(seed=7, opponents="mixed", learning_rate=0.001,
                                  entropy=0.01, hidden_size=16, episodes=episodes,
                                  output=str(output), checkpoint_every=2, resume=resume, check=True)

    def test_legal_policy_including_interrupts(self):
        agent = NeuralAgent(LegalActionScorer(16))
        saw_interrupt = False
        for seed in range(4):
            game = Game(GameConfig(4, check_invariants=True), seed=seed)
            while not game.done:
                observation = game.observe()
                features = encode_actions(observation)
                self.assertEqual(features.shape, (len(observation.legal_actions), FEATURE_DIM))
                saw_interrupt |= observation.phase == Phase.BOMB_RESPONSE
                action = agent.act(observation)
                self.assertIn(action, observation.legal_actions)
                game.step(action)
        self.assertTrue(saw_interrupt)

    def test_update_roundtrip_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.manual_seed(7)
            initial = LegalActionScorer(16)
            full = train(self.args(root / "full", episodes=4))
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial.parameters(), full.parameters())))
            train(self.args(root / "split"))
            resumed = train(self.args(root / "split", resume=root / "split/latest.pt"))
            restored, saved = load_checkpoint(root / "split/latest.pt")
            self.assertEqual(saved["episode"], 4)
            for a, b, c in zip(full.parameters(), resumed.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(a, b))
                self.assertTrue(torch.equal(b, c))

    def test_evaluation_accounting(self):
        report = evaluate(LegalActionScorer(16), games=4, seed=10000, check=True)
        self.assertEqual(len(report["reports"]), 9)
        for row in report["reports"]:
            self.assertEqual(sum(row["placement_counts"]), 4)
            self.assertAlmostEqual(row["mean_payoff"], 1 - 4 * row["last_place_rate"])
            low, high = row["last_place_95pct_wilson"]
            self.assertLessEqual(low, row["last_place_rate"] + 1e-12)
            self.assertGreaterEqual(high, row["last_place_rate"] - 1e-12)

    def test_original_cli_neural_play_and_evaluate(self):
        from tienlen.__main__ import main
        from tienlen.simulation import evaluate as evaluate_lineup

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                train(self.args(root, episodes=1))
            checkpoint = root / "latest.pt"
            common = ["--players", "4", "--agents", "neural", "heuristic", "random", "random",
                      "--checkpoint", str(checkpoint), "--seed", "10000", "--check"]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["play", *common, "--trace", "--show-hands"]), 0)
            self.assertIn("Seat 0 (neural)", output.getvalue())
            self.assertIn("pile=", output.getvalue())
            self.assertIn("Finish order", output.getvalue())
            for rotate in (True, False):
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["evaluate", *common, "--games", "4", "--json", str(root / "eval.json"),
                          *([] if rotate else ["--no-rotate"])])
                data = json.loads((root / "eval.json").read_text())
                model, _ = load_checkpoint(checkpoint)
                expected = evaluate_lineup(["neural", "heuristic", "random", "random"],
                                           num_games=4, seed=10000, rotate_seats=rotate,
                                           neural_agent=NeuralAgent(model))
                self.assertEqual(data["agents"][0]["label"], "neural_0")
                self.assertEqual(data["policy"], "greedy")
                self.assertEqual(data["rotate_seats"], rotate)
                self.assertEqual([s["placement_counts"] for s in data["agents"]],
                                 [list(s.placement_counts) for s in expected.agents])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["evaluate", *common, "--seed", "7"])


if __name__ == "__main__":
    unittest.main()
