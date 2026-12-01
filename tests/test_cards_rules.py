import random
import unittest
from itertools import combinations

from tienlen import (
    Action, ActionKind, Card, Combination, CombinationKind as Kind,
    DECK, GameConfig, Suit, can_beat, format_cards, generate_combinations,
    is_bomb_against, parse_cards,
)


def combo(text):
    return Combination(parse_cards(text))


def oracle_kind(cards):
    """Independent subset oracle: no production classification helpers."""
    ranks = [card.id // 4 for card in cards]
    unique = sorted(set(ranks))
    n = len(cards)
    if not n:
        return None
    if len(unique) == 1 and n <= 4:
        return {1: Kind.SINGLE, 2: Kind.PAIR, 3: Kind.TRIPLE, 4: Kind.QUARTET}[n]
    if 12 in unique or any(b - a != 1 for a, b in zip(unique, unique[1:])):
        return None
    if len(unique) == n and n >= 3:
        return Kind.STRAIGHT
    if len(unique) >= 3 and all(ranks.count(rank) == 2 for rank in unique):
        return Kind.DOUBLE_SEQUENCE
    return None


class CardTests(unittest.TestCase):
    def test_all_cards_round_trip_and_order(self):
        self.assertEqual(len(set(DECK)), 52)
        self.assertEqual(DECK[0], Card.parse("3S"))
        self.assertEqual(DECK[-1], Card.parse("2H"))
        for index, card in enumerate(DECK):
            self.assertEqual(Card.from_id(index), card)
            self.assertEqual(Card.parse(str(card)), card)
            self.assertEqual(card.id, index)
        self.assertEqual(tuple(sorted(reversed(DECK))), DECK)

    def test_unicode_and_aliases(self):
        self.assertEqual(Card.parse(" t♠️ "), Card.parse("10S"))
        self.assertEqual(Card.parse("a♥"), Card.parse("AH"))
        self.assertEqual(format_cards(parse_cards("2H,3S 10C")), "3S 10C 2H")
        self.assertEqual(Card(0, 3), Card(0, Suit.HEARTS))

    def test_invalid_cards(self):
        for text in ("", "3", "1S", "11S", "3X", "joker", None):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Card.parse(text)
        for card_id in (-1, 52, True, 1.0, "0"):
            with self.subTest(card_id=card_id), self.assertRaises(ValueError):
                Card.from_id(card_id)
        for rank, suit in ((-1, 0), (13, 0), (True, 0), (0, True), (0, 4), (0, 0.0)):
            with self.subTest(rank=rank, suit=suit), self.assertRaises(ValueError):
                Card(rank, suit)
        with self.assertRaises(ValueError):
            parse_cards("3S 3S")

    def test_configuration_validation(self):
        for n in (2, 3, 4):
            self.assertEqual(GameConfig(n).num_players, n)
        self.assertEqual(GameConfig(3, 17).cards_per_player, 17)
        for kwargs in ({"num_players": 1}, {"num_players": 5}, {"num_players": True},
                       {"cards_per_player": 0}, {"num_players": 4, "cards_per_player": 14},
                       {"cards_per_player": 1.5}, {"allow_passed_bombs": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GameConfig(**kwargs)


class CombinationTests(unittest.TestCase):
    def test_recognizes_all_six_types(self):
        cases = {"3S": Kind.SINGLE, "4S 4H": Kind.PAIR, "9S 9C 9H": Kind.TRIPLE,
                 "AS AC AD AH": Kind.QUARTET, "9C 10D JC": Kind.STRAIGHT,
                 "5C 5S 6H 6D 7C 7D": Kind.DOUBLE_SEQUENCE}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(combo(text).kind, expected)
        self.assertEqual(combo("AH KS QD").highest, Card.parse("AH"))
        self.assertEqual(combo("3S 3H 4S 4C 5S 5D 6C 6H").kind, Kind.DOUBLE_SEQUENCE)

    def test_rejects_invalid_combinations(self):
        for text in ("", "3S 4S", "3S 3H 4S 4C", "3S 3C 4S", "3S 4C 6H",
                     "QS KH AS 2S", "AS 2S 3S", "AS AH 2S 2H 3S 3H"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                combo(text)
        with self.assertRaises(ValueError):
            Combination((Card.parse("3S"), Card.parse("3S")))
        with self.assertRaises(ValueError):
            Combination((0, 1))

    def test_combinations_and_actions_are_canonical(self):
        self.assertEqual(combo("5H 3C 4S"), combo("3C 4S 5H"))
        self.assertEqual(Action.play(parse_cards("5H 3C 4S")),
                         Action(ActionKind.PLAY, combo("3C 4S 5H")))
        for args in ((ActionKind.PLAY,), ("play",), (ActionKind.PASS, combo("3S"))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Action(*args)

    def test_rank_and_suit_comparison(self):
        for high, low in (("4S", "3H"), ("3H", "3D"), ("2S", "AH"),
                          ("4S 4H", "4C 4D"), ("9S 9C 9H", "9S 9C 9D"),
                          ("9S 10S JD", "9H 10D JC"),
                          ("3S 3H 4S 4C 5S 5H", "3C 3D 4D 4H 5C 5D")):
            with self.subTest(high=high, low=low):
                self.assertTrue(can_beat(combo(high), combo(low)))
                self.assertFalse(can_beat(combo(low), combo(high)))
        self.assertFalse(can_beat(combo("3S"), combo("3S")))

    def test_must_match_type_and_length(self):
        for candidate, target in (("4S 4H", "3S"), ("5S 6S 7S 8S", "3S 4S 5S"),
                                  ("4S 4H 5S 5H 6S 6H 7S 7H", "3S 3H 4S 4H 5S 5H"),
                                  ("AS AC AD AH", "KS")):
            with self.subTest(candidate=candidate, target=target):
                self.assertFalse(can_beat(combo(candidate), combo(target)))

    def test_bomb_thresholds(self):
        quartet = combo("3S 3C 3D 3H")
        doubles = [combo("3S 3C 4S 4C 5S 5C"),
                   combo("3S 3C 4S 4C 5S 5C 6S 6C"),
                   combo("3S 3C 4S 4C 5S 5C 6S 6C 7S 7C")]
        targets = [combo("2H"), combo("2S 2H"), combo("2S 2C 2H")]
        for index, target in enumerate(targets):
            self.assertEqual(is_bomb_against(quartet, target), index < 2)
            for pairs, candidate in enumerate(doubles, start=3):
                self.assertEqual(is_bomb_against(candidate, target), pairs >= index + 3)
                self.assertEqual(can_beat(candidate, target), pairs >= index + 3)
        self.assertFalse(is_bomb_against(quartet, combo("2S 2C 2D 2H")))
        self.assertFalse(is_bomb_against(quartet, combo("AH")))
        self.assertFalse(is_bomb_against(combo("2H"), combo("2S")))
        self.assertTrue(can_beat(combo("2H"), combo("2S")))

    def test_after_bomb_normal_type_matching_resumes(self):
        low = combo("3S 3C 3D 3H")
        self.assertTrue(can_beat(combo("4S 4C 4D 4H"), low))
        self.assertFalse(can_beat(combo("5S 5H 6S 6H 7S 7H"), low))
        self.assertFalse(can_beat(low, combo("3S 3C 4S 4C 5S 5C")))

    def test_empty_generator(self):
        self.assertEqual(generate_combinations(()), ())

    def test_generator_matches_independent_exhaustive_oracle(self):
        rng = random.Random(51)
        hands = [parse_cards("3S 3C 3D 3H 4S 4C 4D 4H 5S 5C 5D 5H"),
                 parse_cards("JS JC QS QC KS KC AS AC 2S 2C"),
                 parse_cards("3S 4S 5S 6S 7S 8S 9S 10S JS QS KS AS 2S"),
                 parse_cards("3S 3C 4S 4C 5S 5C 6S 6C 7S 7C 8S 8C 9S 9C 10S 10C JS")]
        hands += [tuple(sorted(rng.sample(DECK, rng.randint(1, 11)))) for _ in range(60)]
        for hand in hands:
            expected = {}
            for size in range(1, len(hand) + 1):
                for subset in combinations(hand, size):
                    kind = oracle_kind(subset)
                    if kind is not None:
                        expected[subset] = kind
            actual = generate_combinations(hand)
            with self.subTest(hand=format_cards(hand)):
                self.assertEqual(len(actual), len(set(actual)), "duplicate generated action")
                self.assertEqual({c.cards: c.kind for c in actual}, expected)
                self.assertEqual(generate_combinations(reversed(hand)), actual)
