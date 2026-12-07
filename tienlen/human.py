"""Optional terminal interface. Automated simulation does not import this module."""

from .cards import format_cards
from .models import ActionKind, Phase
from .simulation import run_game


class QuitGame(Exception):
    """The human ended the session without completing the hand."""


class HumanAgent:
    def __init__(self, read=None, write=None):
        self.read = read if read is not None else input
        self.write = write if write is not None else print

    def act(self, observation):
        o = observation
        if o.player_id != o.current_player or not o.legal_actions:
            raise ValueError("human needs a live observation for the acting player")
        self.write(f"\nYour turn: seat {o.player_id}")
        self.write(f"Your hand: {format_cards(o.hand)}")
        self.write("Cards remaining: " + ", ".join(
            f"seat {seat}: {count}" for seat, count in enumerate(o.hand_sizes)))
        self.write(f"Table: {o.table} (seat {o.table_owner})" if o.table else "Table: empty")
        self.write(f"Passed seats: {o.passed_players}; finished seats: {o.finish_order}")
        if o.phase == Phase.BOMB_RESPONSE:
            self.write("Bomb opportunity: declining does not pass your ordinary turn.")
        else:
            self.write("Choose a legal play, or pass if offered.")
        for number, action in enumerate(o.legal_actions, 1):
            label = ("Pass" if action.kind == ActionKind.PASS else
                     "Decline bomb" if action.kind == ActionKind.DECLINE_BOMB else str(action))
            self.write(f"  {number}: {label}")
        while True:
            try:
                answer = self.read("Move number (q to quit): ").strip()
            except (EOFError, KeyboardInterrupt) as exc:
                raise QuitGame from exc
            if answer.lower() in ("q", "quit", "exit"):
                raise QuitGame
            try:
                number = int(answer)
                if 1 <= number <= len(o.legal_actions):
                    return o.legal_actions[number - 1]
            except ValueError:
                pass
            self.write(f"Enter a number from 1 to {len(o.legal_actions)}, or q to quit.")


def run_interactive(game, agents, write=print):
    """Use the existing runner, printing only public events before each decision."""
    seen = 0

    def show_events(history):
        nonlocal seen
        for event in history[seen:]:
            write(f"pile={event.pile_index} seat={event.player_id} "
                  f"phase={event.phase.value} {event.kind.value} {format_cards(event.cards)}".rstrip())
        seen = len(history)

    class DisplayAgent:
        def __init__(self, agent):
            self.agent = agent

        def act(self, observation):
            show_events(observation.history)
            return self.agent.act(observation)

    result = run_game(game, [DisplayAgent(agent) for agent in agents])
    show_events(game.history)  # Include the final play and game-over events.
    return result
