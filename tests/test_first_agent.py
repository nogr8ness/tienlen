import contextlib
import io
import unittest

from tienlen import FirstLegalAgent, Game, GameConfig, evaluate
from tienlen.__main__ import main
from tienlen.human import HumanAgent


class FirstLegalTests(unittest.TestCase):
    def test_matches_human_option_one_through_complete_games(self):
        agent = FirstLegalAgent()
        human = HumanAgent(lambda _: "1", lambda _: None)
        for n in (2, 3, 4):
            game = Game(GameConfig(n, check_invariants=True), seed=42)
            while not game.done:
                observation = game.observe()
                self.assertEqual(agent.act(observation), human.act(observation))
                game.step(agent.act(observation))
            with self.assertRaises(ValueError):
                agent.act(game.observe(0))

    def test_cli_and_evaluation(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["play", "--agents", "first", "heuristic", "--check"]), 0)
            self.assertEqual(main(["evaluate", "--agents", "first", "random", "--games", "4"]), 0)
        report = evaluate(["first"] * 4, num_games=4, check_invariants=True)
        self.assertEqual(report.agents[0].label, "first_0")
        self.assertEqual(sum(a.mean_payoff for a in report.agents), 0)
