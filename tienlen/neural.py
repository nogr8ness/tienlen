"""Optional PyTorch policy: one shared scorer over observation/action pairs."""

import torch
from torch import nn

from .models import ActionKind, Phase
from .rules import CombinationKind


def _cards(cards):
    bits = [0.0] * 52
    for card in cards:
        bits[card.id] = 1.0
    return bits


def encode_actions(observation):
    """Use only public facts and own cards; seats are relative to the observer."""
    o = observation
    n = len(o.hand_sizes)
    if not 2 <= n <= 4 or o.player_id != o.current_player or not o.legal_actions:
        raise ValueError("policy requires an acting two-to-four-player observation")
    seats = [(o.player_id + offset) % n for offset in range(n)]
    state = _cards(o.hand) + _cards(o.played_cards)
    state += _cards(o.table.cards if o.table else ())
    for seat in seats:
        state += [o.hand_sizes[seat] / 13, float(seat in o.active_players),
                  float(seat in o.passed_players), float(seat == o.table_owner)]
    # Keep checkpoint dimensions and four-player features unchanged. Missing
    # clockwise seats have zero cards and no active/passed/table-owner flags.
    state += [0.0] * (4 * (4 - n))
    state += [float(o.phase == Phase.BOMB_RESPONSE)]
    rows = []
    for action in o.legal_actions:
        combo = action.combination
        rows.append(state + _cards(action.cards)
                    + [float(action.kind == kind) for kind in ActionKind]
                    + [float(combo is not None and combo.kind == kind)
                       for kind in CombinationKind]
                    + [len(action.cards) / 13])
    return torch.tensor(rows, dtype=torch.float32)


FEATURE_DIM = 52 * 4 + 16 + 1 + len(ActionKind) + len(CombinationKind) + 1


class LegalActionScorer(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.layers = nn.Sequential(nn.Linear(FEATURE_DIM, hidden_size), nn.Tanh(),
                                    nn.Linear(hidden_size, hidden_size), nn.Tanh(),
                                    nn.Linear(hidden_size, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)


class NeuralAgent:
    """Greedy evaluation policy; training samples from softmax instead."""
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def act(self, observation):
        index = self.model(encode_actions(observation)).argmax().item()
        return observation.legal_actions[index]


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1 or checkpoint.get("feature_dim") != FEATURE_DIM:
        raise ValueError("unsupported checkpoint or feature encoding")
    model = LegalActionScorer(checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint
