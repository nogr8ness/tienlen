import contextlib
import io
import unittest
from unittest.mock import patch

from tienlen import Game, GameConfig, RandomAgent, run_game
from tienlen.__main__ import main
from tienlen.human import HumanAgent, QuitGame, run_interactive
from .test_game import scenario, play


class HumanTests(unittest.TestCase):
    def test_invalid_input_and_private_display(self):
        game = scenario("3S 5S", "4H 6H", opening=True)
        output = []
        answers = iter(("bad", "0", "999", "1"))
        before = game.snapshot()
        action = HumanAgent(lambda _: next(answers), output.append).act(game.observe())
        self.assertIn(action, game.legal_actions())
        self.assertEqual(game.snapshot(), before)
        self.assertNotIn("4H", "\n".join(output))
        self.assertNotIn("6H", "\n".join(output))
        self.assertEqual(sum("Enter a number" in line for line in output), 3)

    def test_bomb_decline_and_pass(self):
        game = scenario("2S 3S 9H", "4S 6S")
        play(game, "2S")
        output = []
        agent = HumanAgent(lambda _: "1", output.append)
        action = agent.act(game.observe())
        self.assertEqual(action.kind.value, "decline_bomb")
        self.assertIn("declining does not pass", "\n".join(output))
        game.step(action)
        self.assertEqual(agent.act(game.observe()).kind.value, "pass")

    def test_quit_eof_and_interrupt(self):
        game = Game(seed=1)
        for answer in ("q", "QUIT", EOFError(), KeyboardInterrupt()):
            def read(_):
                if isinstance(answer, BaseException):
                    raise answer
                return answer
            with self.assertRaises(QuitGame):
                HumanAgent(read, lambda _: None).act(game.observe())

    def test_interactive_runner_preserves_results_and_prints_final_events(self):
        for n in (2, 3, 4):
            first = Game(GameConfig(n, check_invariants=True), seed=42)
            second = Game(GameConfig(n, check_invariants=True), seed=42)
            output = []
            actual = run_interactive(first, [RandomAgent(i) for i in range(n)], output.append)
            expected = run_game(second, [RandomAgent(i) for i in range(n)])
            self.assertEqual(actual, expected)
            self.assertEqual(len(output), len(first.history))
            self.assertIn("game_over", output[-1])

    def test_cli_complete_quit_and_rejected_options(self):
        for opponent in ("random", "heuristic"):
            output = io.StringIO()
            with patch("builtins.input", return_value="1"), contextlib.redirect_stdout(output):
                self.assertEqual(main(["play", "--agents", "human", opponent, "--check"]), 0)
            self.assertIn("Finish order", output.getvalue())
            self.assertIn("Your hand:", output.getvalue())
        output = io.StringIO()
        with patch("builtins.input", return_value="q"), contextlib.redirect_stdout(output):
            main(["play", "--agents", "human", "random"])
        self.assertIn("Game cancelled", output.getvalue())
        self.assertNotIn("Payoffs by seat", output.getvalue())
        for arguments in (["evaluate", "--agents", "human", "random"],
                          ["play", "--agents", "human", "human"],
                          ["play", "--agents", "human", "random", "--show-hands"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(arguments)


if __name__ == "__main__":
    unittest.main()
