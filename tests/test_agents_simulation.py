import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tienlen import (
    Action, DECLINE_BOMB, EventKind, Game, GameConfig, HeuristicAgent,
    IllegalActionError, PASS, Phase, RandomAgent, evaluate, parse_cards, run_game,
)
from tienlen.__main__ import main
from .test_game import play, scenario


class AgentTests(unittest.TestCase):
    def test_random_is_reproducible_and_can_choose_every_legal_action(self):
        game = scenario("3S 5S 7S", "4S 6S 8S")
        obs = game.observe()
        first, second = RandomAgent(91), RandomAgent(91)
        actions = [first.act(obs) for _ in range(100)]
        self.assertEqual(actions, [second.act(obs) for _ in range(100)])
        self.assertEqual(set(actions), set(obs.legal_actions))

    def test_agents_finish_immediately_when_heuristic_can(self):
        game = scenario("3S 4S 5S", "6S 7S 8S")
        action = HeuristicAgent().act(game.observe())
        self.assertEqual(action, Action.play(parse_cards("3S 4S 5S")))
        game.step(action)
        self.assertTrue(game.done)

    def test_heuristic_prefers_shedding_group_on_lead(self):
        game = scenario("3S 4S 5S 9H", "6S 7S 8S 10H")
        self.assertEqual(HeuristicAgent().act(game.observe()),
                         Action.play(parse_cards("3S 4S 5S")))

    def test_heuristic_uses_weaker_card_on_equal_cost_response(self):
        game = scenario("3S 9H 10H JS", "4S 6H")
        play(game, "3S")
        self.assertEqual(HeuristicAgent().act(game.observe()), Action.play(parse_cards("4S")))

    def test_heuristic_can_only_pass(self):
        game = scenario("AH 3S", "4S 6S")
        play(game, "AH")
        self.assertEqual(HeuristicAgent().act(game.observe()), PASS)

    def test_heuristic_saves_bomb_unless_owner_nearly_out(self):
        game = scenario("2S 3S 9H 10H", "4S 4C 4D 4H 5S 6S 7S 8S")
        play(game, "2S")
        self.assertEqual(HeuristicAgent().act(game.observe()), DECLINE_BOMB)
        near = scenario("2S 3S", "4S 4C 4D 4H 5S 6S 7S 8S")
        play(near, "2S")
        self.assertEqual(HeuristicAgent().act(near.observe()),
                         Action.play(parse_cards("4S 4C 4D 4H")))

    def test_agents_reject_nonacting_and_terminal_observations(self):
        game = scenario("3S", "4S", opening=True)
        for agent in (RandomAgent(1), HeuristicAgent()):
            with self.assertRaises(ValueError):
                agent.act(game.observe(1))
        play(game, "3S")
        for agent in (RandomAgent(1), HeuristicAgent()):
            with self.assertRaises(ValueError):
                agent.act(game.observe(0))

    def test_heuristic_deterministic_and_only_uses_observation(self):
        game = Game(GameConfig(4), seed=9)
        obs = game.observe()
        before = game.snapshot()
        self.assertEqual(HeuristicAgent().act(obs), HeuristicAgent().act(obs))
        self.assertEqual(game.snapshot(), before)
        # Reconstructing the observation alone is sufficient to act.
        self.assertIn(HeuristicAgent().act(replace(obs)), obs.legal_actions)


class SimulationTests(unittest.TestCase):
    def test_complete_game_and_terminal_runner(self):
        game = Game(GameConfig(4, check_invariants=True), seed=7)
        agents = [HeuristicAgent(), RandomAgent(1), RandomAgent(2), RandomAgent(3)]
        result = run_game(game, agents)
        self.assertEqual(set(result.finish_order), {0, 1, 2, 3})
        self.assertEqual(result.payoffs, game.payoffs())
        self.assertEqual(result.decisions, result.plays + result.passes + result.bomb_declines)
        self.assertGreater(result.decisions, 0)
        self.assertEqual(run_game(game, agents), result)

    def test_runner_counts_include_manual_opening(self):
        first = Game(seed=7)
        second = Game(seed=7)
        first_agents = [RandomAgent(1), RandomAgent(2)]
        second_agents = [RandomAgent(1), RandomAgent(2)]
        first.step(first_agents[first.current_player].act(first.observe()))
        result = run_game(first, first_agents)
        self.assertEqual(result, run_game(second, second_agents))

    def test_runner_rejects_invalid_inputs_and_truncation(self):
        game = Game(seed=4)
        with self.assertRaises(ValueError):
            run_game(game, [RandomAgent(1)])
        with self.assertRaises(ValueError):
            run_game(game, [RandomAgent(1), RandomAgent(2)], max_decisions=0)
        with self.assertRaises(RuntimeError):
            run_game(game, [RandomAgent(1), RandomAgent(2)], max_decisions=1)

    def test_bad_agent_cannot_bypass_legal_actions(self):
        class BadAgent:
            def act(self, observation):
                return PASS

        game = Game(seed=1)
        with self.assertRaises(IllegalActionError):
            run_game(game, [BadAgent(), BadAgent()])

    def test_evaluation_accounting_seeds_and_rotation(self):
        names = ("heuristic", "random", "random", "random")
        report = evaluate(names, num_games=12, seed=10, check_invariants=True)
        self.assertEqual(report, evaluate(names, num_games=12, seed=10, check_invariants=True))
        self.assertEqual(report.games, 12)
        self.assertTrue(report.rotate_seats)
        self.assertAlmostEqual(sum(s.first_place_rate for s in report.agents), 1)
        self.assertAlmostEqual(sum(s.avoid_last_rate for s in report.agents), 3)
        self.assertAlmostEqual(sum(s.mean_payoff for s in report.agents), 0)
        for place in range(4):
            self.assertEqual(sum(s.placement_counts[place] for s in report.agents), 12)
        for stats in report.agents:
            self.assertEqual(sum(stats.placement_counts), 12)
        # Verify the aggregate counts against a separate explicit reconstruction.
        expected = [[0] * 4 for _ in names]
        for index in range(12):
            game = Game(GameConfig(4), seed=10 + index)
            identity_by_seat = [(seat + index) % 4 for seat in range(4)]
            agents = [HeuristicAgent() if names[identity] == "heuristic" else
                      RandomAgent(10 + 1_000_003 * (index + 1) + 97 * identity)
                      for identity in identity_by_seat]
            result = run_game(game, agents)
            for place, seat in enumerate(result.finish_order):
                expected[identity_by_seat[seat]][place] += 1
        self.assertEqual([s.placement_counts for s in report.agents], [tuple(c) for c in expected])

    def test_evaluate_without_rotation_and_invalid_arguments(self):
        self.assertFalse(evaluate(("random", "random"), num_games=2,
                                  rotate_seats=False).rotate_seats)
        for names, kwargs in ((("unknown", "random"), {}), (("random",), {}),
                              (("random", "random"), {"num_games": 0}),
                              (("random", "random"), {"seed": "1"}),
                              (("random", "random"), {"rotate_seats": 1})):
            with self.subTest(names=names, kwargs=kwargs), self.assertRaises(ValueError):
                evaluate(names, **kwargs)

    def test_randomized_games_preserve_invariants_and_terminate(self):
        configurations = [GameConfig(n, c, check_invariants=True)
                          for n, c in ((2, 1), (2, 13), (2, 26), (3, 13), (3, 17), (4, 13))]
        configurations += [GameConfig(4, out_of_turn_bombs=False, check_invariants=True),
                           GameConfig(4, allow_passed_bombs=False, check_invariants=True)]
        for config_index, config in enumerate(configurations):
            for seed in range(30):
                with self.subTest(config=config, seed=seed):
                    game = Game(config, seed=seed + config_index * 100)
                    agents = [(HeuristicAgent() if (seed + seat) % 2 else RandomAgent(seed + seat))
                              for seat in range(config.num_players)]
                    result = run_game(game, agents, max_decisions=2000)
                    game.assert_invariants()
                    self.assertEqual(sorted(result.finish_order), list(range(config.num_players)))
                    self.assertGreater(len(game.observe(game.loser).hand), 0)
                    self.assertLessEqual(result.plays, config.num_players * config.cards_per_player)
                    self.assertEqual(sum(e.kind == EventKind.FINISH for e in game.history),
                                     config.num_players - 1)


class CLITests(unittest.TestCase):
    def test_neural_cli_validation(self):
        for command in ("play", "evaluate"):
            for arguments, message in (
                (["--players", "4", "--agents", "neural", "random", "random", "random"],
                 "require --checkpoint"),
                (["--agents", "neural", "random", "--checkpoint", "missing.pt"], "require --players 4"),
                (["--checkpoint", "missing.pt"], "requires at least one neural"),
                (["--players", "4", "--agents", "neural", "neural", "random", "random",
                  "--checkpoints", "one.pt"], "one path per neural"),
                (["--checkpoint", "one.pt", "--checkpoints", "two.pt"], "not allowed with argument"),
            ):
                error = io.StringIO()
                with contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                    main([command, *arguments])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, error.getvalue())

    def test_verification_example(self):
        from examples.verify_baselines import main as verify

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(verify(["--games", "1", "--output", str(path)]), 0)
            data = json.loads(path.read_text())
            self.assertEqual(len(data["reports"]), 5)
            self.assertTrue(all(r["games"] == 1 for r in data["reports"]))

    def test_play_and_example_options(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["play", "--players", "3", "--cards-per-player", "17",
                         "--agents", "heuristic", "random", "random", "--trace", "--show-hands", "--check"])
        self.assertEqual(code, 0)
        self.assertIn("Finish order", output.getvalue())
        self.assertIn("Seat 0", output.getvalue())
        self.assertIn("pile=", output.getvalue())

    def test_evaluation_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            with contextlib.redirect_stdout(io.StringIO()):
                main(["evaluate", "--games", "4", "--json", str(path), "--check"])
            data = json.loads(path.read_text())
        self.assertEqual(data["games"], 4)
        self.assertEqual(data["agents"][0]["label"], "heuristic_0")

    def test_invalid_agent_count_fails(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main(["play", "--players", "4", "--agents", "random", "random"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
