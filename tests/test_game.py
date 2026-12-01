import random
import unittest
from dataclasses import FrozenInstanceError, fields

from tienlen import (
    Action, Card, DECLINE_BOMB, EventKind, Game, GameConfig,
    IllegalActionError, Observation, PASS, Phase, RandomAgent,
    parse_cards, run_game,
)


def scenario(*hands, opening=False, **config):
    game = Game(GameConfig(num_players=len(hands), check_invariants=True, **config), seed=10)
    kwargs = {} if opening else {"previous_winner": 0, "previous_loser": 1}
    game.reset(hands=[parse_cards(hand) for hand in hands], **kwargs)
    return game


def play(game, text):
    return game.step(Action.play(parse_cards(text)))


def decline_all(game):
    while game.phase == Phase.BOMB_RESPONSE:
        game.step(DECLINE_BOMB)


class DealTests(unittest.TestCase):
    def test_deal_sizes_undealt_and_opening(self):
        for players, cards in ((2, 13), (3, 13), (3, 17), (4, 13)):
            with self.subTest(players=players, cards=cards):
                game = Game(GameConfig(players, cards, check_invariants=True), seed=42)
                state = game.snapshot()
                self.assertEqual(tuple(map(len, state.hands)), (cards,) * players)
                self.assertEqual(len(state.undealt), 52 - players * cards)
                lowest = min(c for hand in state.hands for c in hand)
                self.assertEqual(game.legal_actions(), (Action.play((lowest,)),))
                if players == 4:
                    self.assertEqual(lowest, Card.parse("3S"))
                self.assertEqual(sum(game.payoffs()), 0)

    def test_seed_reproducibility_and_global_rng_isolation(self):
        random.seed(914)
        before = random.getstate()
        one = Game(seed=81)
        two = Game(seed=81)
        self.assertEqual(one.snapshot(), two.snapshot())
        self.assertEqual(random.getstate(), before)
        one.reset(seed=18)
        two.reset(seed=18)
        self.assertEqual(one.snapshot(), two.snapshot())

    def test_first_play_is_lowest_single_not_lowest_combination(self):
        game = scenario("5S 5H 8S", "4C 4H 7S", opening=True)
        self.assertEqual(game.current_player, 1)
        self.assertEqual(game.legal_actions(), (Action.play(parse_cards("4C")),))
        before = game.snapshot()
        with self.assertRaises(IllegalActionError):
            play(game, "4C 4H")
        self.assertEqual(game.snapshot(), before)

    def test_subsequent_hand_previous_winner_leads_anything(self):
        game = scenario("5S 5H 8S", "3S 4H 7S")
        self.assertEqual(game.current_player, 0)
        self.assertEqual(game.observe().dealer, 1)
        self.assertIn(Action.play(parse_cards("5S 5H")), game.legal_actions())
        self.assertNotIn(PASS, game.legal_actions())

    def test_invalid_reset_does_not_replace_state(self):
        game = Game(seed=5)
        before = game.snapshot()
        invalid = [dict(hands=[parse_cards("3S"), parse_cards("3S")]),
                   dict(hands=[(), parse_cards("3S")]), dict(hands=[parse_cards("3S")]),
                   dict(previous_winner=0), dict(previous_winner=0, previous_loser=0),
                   dict(previous_winner=0, previous_loser=1, dealer=0), dict(dealer=2)]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                game.reset(**kwargs)
            self.assertEqual(game.snapshot(), before)

    def test_next_hand_carries_winner_and_loser(self):
        game = scenario("3S", "4S", opening=True)
        with self.assertRaises(ValueError):
            game.next_hand()
        play(game, "3S")
        self.assertTrue(game.done)
        observation = game.next_hand(seed=91)
        self.assertEqual(observation.current_player, 0)
        self.assertEqual(observation.dealer, 1)
        self.assertIsNone(observation.opening_card)
        self.assertEqual(observation.finish_order, ())
        self.assertEqual(observation.history, ())


class TurnTests(unittest.TestCase):
    def test_pass_clears_pile_and_owner_leads(self):
        game = scenario("3S 5S 7S", "4S 6S 8S", opening=True)
        play(game, "3S")
        result = game.step(PASS)
        self.assertEqual(game.current_player, 0)
        self.assertIsNone(game.observe().table)
        self.assertEqual(game.observe().passed_players, ())
        self.assertEqual(game.observe().pile_index, 1)
        self.assertEqual(game.snapshot().discarded_cards, parse_cards("3S"))
        self.assertNotIn(PASS, game.legal_actions())
        self.assertIn(EventKind.PILE_CLEARED, [event.kind for event in result.events])

    def test_pass_locks_player_out_until_new_pile(self):
        game = scenario("3S 6S 9S", "4S 7S 10S", "5S 8S JS")
        play(game, "3S")
        game.step(PASS)  # Seat 1 is locked out.
        play(game, "5S")
        self.assertEqual(game.current_player, 0)
        play(game, "6S")
        self.assertEqual(game.current_player, 2)
        self.assertEqual(game.legal_actions(1), ())
        game.step(PASS)
        self.assertEqual(game.current_player, 0)
        self.assertEqual(game.observe().passed_players, ())

    def test_regular_play_can_circle_more_than_once(self):
        game = scenario("3S 6S 9S", "4S 7S 10S", "5S 8S JS")
        for text, next_player in (("3S", 1), ("4S", 2), ("5S", 0), ("6S", 1)):
            play(game, text)
            self.assertEqual(game.current_player, next_player)

    def test_invalid_steps_are_atomic(self):
        game = scenario("3S 5S 7S", "4S 6S 8S")
        before = game.snapshot()
        for action in (PASS, DECLINE_BOMB, Action.play(parse_cards("4S")), None):
            with self.subTest(action=action), self.assertRaises(IllegalActionError):
                game.step(action)
            self.assertEqual(game.snapshot(), before)
        with self.assertRaises(IllegalActionError):
            game.step(Action.play(parse_cards("3S")), player_id=1)
        self.assertEqual(game.snapshot(), before)
        play(game, "5S")
        before = game.snapshot()
        with self.assertRaises(IllegalActionError):
            play(game, "4S")
        self.assertEqual(game.snapshot(), before)

    def test_player_finishes_but_others_keep_playing(self):
        game = scenario("3S", "4S 6S", "5S 7S", opening=True)
        result = play(game, "3S")
        self.assertFalse(result.terminated)
        self.assertEqual(game.finish_order, (0,))
        self.assertEqual(result.rewards, (0, 0, 0))
        self.assertEqual(game.current_player, 1)
        play(game, "4S")
        play(game, "5S")
        self.assertEqual(game.current_player, 1)
        self.assertEqual(game.observe(0).legal_actions, ())

    def test_finished_pile_owner_passes_lead_clockwise(self):
        game = scenario("3S", "4S 6S", "5S 7S", opening=True)
        play(game, "3S")
        game.step(PASS)
        game.step(PASS)
        self.assertEqual(game.current_player, 1)
        self.assertEqual(game.observe().passed_players, ())
        self.assertIsNone(game.observe().table)

    def test_terminal_ranking_and_stake_payoffs(self):
        game = scenario("3S", "4S", "5S", opening=True)
        play(game, "3S")
        result = play(game, "4S")
        self.assertTrue(game.done)
        self.assertTrue(game.is_terminal())
        self.assertTrue(result.terminated)
        self.assertIsNone(result.observation)
        self.assertEqual(game.finish_order, (0, 1, 2))
        self.assertEqual(game.winner, 0)
        self.assertEqual(game.loser, 2)
        self.assertEqual(result.rewards, (1, 1, -2))
        self.assertEqual(game.observe(2).hand, parse_cards("5S"))
        self.assertEqual(game.legal_actions(), ())
        before = game.snapshot()
        with self.assertRaises(IllegalActionError):
            game.step(PASS)
        with self.assertRaises(ValueError):
            game.observe()
        self.assertEqual(game.snapshot(), before)

    def test_observations_are_immutable_and_hide_private_cards(self):
        game = Game(GameConfig(4), seed=8)
        obs = game.observe()
        self.assertIsInstance(obs.hand, tuple)
        self.assertEqual(obs.hand, game.snapshot().hands[obs.player_id])
        self.assertNotIn("hands", {field.name for field in fields(Observation)})
        self.assertNotIn("undealt", {field.name for field in fields(Observation)})
        with self.assertRaises(FrozenInstanceError):
            obs.current_player = 3
        before = obs.hand
        game.step(obs.legal_actions[0])
        self.assertEqual(obs.hand, before)
        self.assertEqual(obs.history, ())
        for bad_id in (-1, 4, True, "0"):
            with self.assertRaises(ValueError):
                game.observe(bad_id)


class BombWindowTests(unittest.TestCase):
    def test_pair_twos_accepts_quartet_bomb_in_game(self):
        game = scenario("2S 2H 3S", "4S 4C 4D 4H 9S", "5S 6S 7S")
        play(game, "2S 2H")
        self.assertIn(Action.play(parse_cards("4S 4C 4D 4H")), game.legal_actions())
        play(game, "4S 4C 4D 4H")
        self.assertEqual(game.current_player, 2)
        self.assertEqual(game.phase, Phase.NORMAL)

    def test_triple_twos_needs_five_pairs_not_quartet(self):
        game = scenario("2S 2C 2H 3S",
                        "4S 4C 4D 4H 5S 5C 6S 6C 7S 7C 8S 8C 9S 9C 10H", "JS QS")
        play(game, "2S 2C 2H")
        for text in ("4S 4C 4D 4H", "5S 5C 6S 6C 7S 7C", "5S 5C 6S 6C 7S 7C 8S 8C"):
            self.assertNotIn(Action.play(parse_cards(text)), game.legal_actions())
        valid = Action.play(parse_cards("5S 5C 6S 6C 7S 7C 8S 8C 9S 9C"))
        self.assertIn(valid, game.legal_actions())
        game.step(valid)
        self.assertEqual(game.phase, Phase.NORMAL)
        self.assertEqual(game.current_player, 2)

    def test_clockwise_windows_decline_is_not_pass(self):
        game = scenario("2S 3S", "4S 2C", "5S 2H", "6S 7S")
        play(game, "2S")
        for seat in (1, 2, 3):
            self.assertEqual(game.phase, Phase.BOMB_RESPONSE)
            self.assertEqual(game.current_player, seat)
            self.assertEqual(game.legal_actions(), (DECLINE_BOMB,))
            game.step(DECLINE_BOMB)
            self.assertEqual(game.observe().passed_players, ())
        self.assertEqual(game.phase, Phase.NORMAL)
        self.assertEqual(game.current_player, 1)
        self.assertIn(Action.play(parse_cards("2C")), game.legal_actions())
        self.assertIn(PASS, game.legal_actions())

    def test_window_disallows_ordinary_moves_and_normal_pass(self):
        game = scenario("2S 3S", "4S 2H")
        play(game, "2S")
        before = game.snapshot()
        for action in (PASS, Action.play(parse_cards("2H"))):
            with self.assertRaises(IllegalActionError):
                game.step(action)
            self.assertEqual(game.snapshot(), before)

    def test_out_of_turn_bomb_cancels_window_and_sets_new_turn(self):
        game = scenario("2S 3S", "4S 6S", "5S 5C 5D 5H 7S")
        play(game, "2S")
        game.step(DECLINE_BOMB)
        self.assertEqual(game.current_player, 2)
        play(game, "5S 5C 5D 5H")
        self.assertEqual(game.phase, Phase.NORMAL)
        self.assertEqual(game.current_player, 0)
        self.assertEqual(game.observe().table_owner, 2)
        self.assertNotIn(DECLINE_BOMB, game.legal_actions())

    def test_passed_player_bombs_and_rejoins(self):
        game = scenario("3S 5S 2S 9S", "4S 4C 4D 4H 8S 10S", "6S 7S JS")
        play(game, "3S")
        game.step(PASS)
        play(game, "6S")
        play(game, "2S")
        self.assertEqual(game.current_player, 1)
        self.assertIn(1, game.observe().passed_players)
        play(game, "4S 4C 4D 4H")
        self.assertNotIn(1, game.observe().passed_players)
        game.step(PASS)  # Seat 2.
        game.step(PASS)  # Seat 0.
        self.assertEqual(game.current_player, 1)
        play(game, "8S")
        self.assertEqual(game.current_player, 2)

    def test_rejoined_player_can_play_again_on_same_pile(self):
        game = scenario("3S 2S 9S", "4S 4C 4D 4H 7S 7C 7D 7H 10S",
                        "5S 5C 5D 5H 6S 8S")
        play(game, "3S")
        game.step(PASS)
        play(game, "6S")
        play(game, "2S")
        play(game, "4S 4C 4D 4H")
        play(game, "5S 5C 5D 5H")
        game.step(PASS)
        self.assertEqual(game.current_player, 1)
        play(game, "7S 7C 7D 7H")
        self.assertEqual(game.observe().pile_index, 0)

    def test_declining_window_does_not_rejoin_a_passed_player(self):
        game = scenario("3S 5S 2S 9S", "4S 4C 4D 4H 8S 10S", "6S 7S JS")
        play(game, "3S")
        game.step(PASS)
        play(game, "6S")
        play(game, "2S")
        game.step(DECLINE_BOMB)
        self.assertIn(1, game.observe().passed_players)
        game.step(DECLINE_BOMB)
        self.assertEqual(game.current_player, 2)
        self.assertIn(1, game.observe().passed_players)

    def test_alternative_disallows_bombs_after_passing(self):
        game = scenario("3S 5S 2S 9S", "4S 4C 4D 4H 8S 10S", "6S 7S JS",
                        allow_passed_bombs=False)
        play(game, "3S")
        game.step(PASS)
        play(game, "6S")
        play(game, "2S")
        self.assertEqual(game.current_player, 2)
        game.step(DECLINE_BOMB)
        self.assertEqual(game.phase, Phase.NORMAL)
        self.assertEqual(game.current_player, 2)
        game.step(PASS)
        self.assertEqual(game.current_player, 0)

    def test_optional_on_turn_only_mode(self):
        game = scenario("2S 3S", "4S 4C 4D 4H 8S", out_of_turn_bombs=False)
        play(game, "2S")
        self.assertEqual(game.phase, Phase.NORMAL)
        self.assertIn(Action.play(parse_cards("4S 4C 4D 4H")), game.legal_actions())
        play(game, "4S 4C 4D 4H")
        self.assertEqual(game.current_player, 0)

    def test_bomb_can_be_beaten_by_higher_same_type(self):
        game = scenario("2S 3S", "4S 4C 4D 4H 6S", "5S 5C 5D 5H 7S")
        play(game, "2S")
        play(game, "4S 4C 4D 4H")
        self.assertEqual(game.phase, Phase.NORMAL)
        self.assertEqual(game.current_player, 2)
        play(game, "5S 5C 5D 5H")
        game.step(PASS)
        game.step(PASS)
        self.assertEqual(game.current_player, 2)
        self.assertIsNone(game.observe().table)

    def test_new_winning_two_opens_new_windows(self):
        game = scenario("2S 3S", "2C 4S", "2H 5S")
        play(game, "2S")
        decline_all(game)
        play(game, "2C")
        self.assertEqual(game.phase, Phase.BOMB_RESPONSE)
        self.assertEqual(game.current_player, 2)
        game.step(DECLINE_BOMB)
        self.assertEqual(game.current_player, 0)
        game.step(DECLINE_BOMB)
        self.assertEqual(game.current_player, 2)
        self.assertEqual(game.phase, Phase.NORMAL)

    def test_finishing_two_still_offers_bombs_if_game_not_over(self):
        game = scenario("2S", "4S 4C 4D 4H 6S", "5S 7S")
        play(game, "2S")
        self.assertEqual(game.finish_order, (0,))
        self.assertEqual(game.phase, Phase.BOMB_RESPONSE)
        play(game, "4S 4C 4D 4H")
        self.assertFalse(game.done)
        self.assertEqual(game.current_player, 2)

    def test_immediate_elimination_ends_game_before_more_bombs(self):
        game = scenario("2S", "4S 4C 4D 4H 6S")
        play(game, "2S")
        self.assertTrue(game.done)
        self.assertEqual(game.phase, Phase.TERMINAL)
        self.assertEqual(game.finish_order, (0, 1))

    def test_no_hidden_eligibility_leak_in_window_order(self):
        first = scenario("2S 3S", "4S 5S 6S 7S", "8S 8C 8D 8H")
        second = scenario("2S 3S", "8S 8C 8D 8H", "4S 5S 6S 7S")
        play(first, "2S")
        play(second, "2S")
        self.assertEqual(first.observe(0), second.observe(0))
        self.assertEqual(first.current_player, 1)
        self.assertEqual(second.current_player, 1)


if __name__ == "__main__":
    unittest.main()
