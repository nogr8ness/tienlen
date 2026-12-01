"""Run from the project root: python -m examples.play_game."""

from tienlen import Game, GameConfig, HeuristicAgent, RandomAgent, run_game


def main() -> None:
    game = Game(GameConfig(num_players=4, check_invariants=True), seed=42)
    agents = [HeuristicAgent(), RandomAgent(1), RandomAgent(2), RandomAgent(3)]
    result = run_game(game, agents)
    print("First out through loser:", result.finish_order)
    print("Stake payoffs by seat:", result.payoffs)

    # Carry first-out/loser into the next hand's leader/dealer rules.
    observation = game.next_hand(seed=43)
    print("Next hand leader:", observation.current_player)
    print("Next hand dealer:", observation.dealer)


if __name__ == "__main__":
    main()
