import math
import random

import torch
import numpy as np

from .base import BaseAgent, DISCARD_COMBOS
from .networks import DiscardQNetwork, PeggingQNetwork
from ..state import encode_discard_state, encode_pegging_state


class DQNAgent(BaseAgent):
    """DQN agent for both discard and pegging decisions.

    Uses epsilon-greedy exploration with exponential decay.
    Maintains separate Q-networks and target networks for each phase.
    """

    def __init__(
        self,
        discard_lr=1e-4,
        pegging_lr=1e-4,
        hidden_dim=256,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=50000,
    ):
        # Discard networks
        self.discard_q = DiscardQNetwork(state_dim=53, hidden_dim=hidden_dim)
        self.discard_target = DiscardQNetwork(state_dim=53, hidden_dim=hidden_dim)
        self.discard_target.load_state_dict(self.discard_q.state_dict())
        self.discard_optimizer = torch.optim.Adam(
            self.discard_q.parameters(), lr=discard_lr
        )

        # Pegging networks
        self.pegging_q = PeggingQNetwork(state_dim=121, hidden_dim=hidden_dim)
        self.pegging_target = PeggingQNetwork(state_dim=121, hidden_dim=hidden_dim)
        self.pegging_target.load_state_dict(self.pegging_q.state_dict())
        self.pegging_optimizer = torch.optim.Adam(
            self.pegging_q.parameters(), lr=pegging_lr
        )

        # Exploration parameters
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.discard_steps = 0
        self.pegging_steps = 0

        # Training mode flag
        self.training = True

    def _epsilon(self, steps):
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * math.exp(
            -steps / self.epsilon_decay
        )

    def choose_discard(self, hand, is_my_crib):
        """Choose 2 cards to discard using epsilon-greedy over 15 options."""
        state = encode_discard_state(hand, is_my_crib)

        if self.training:
            self.discard_steps += 1
            eps = self._epsilon(self.discard_steps)
            if random.random() < eps:
                return random.choice(DISCARD_COMBOS)

        with torch.no_grad():
            q_values = self.discard_q(torch.FloatTensor(state))
            action_idx = q_values.argmax().item()

        return DISCARD_COMBOS[action_idx]

    def choose_pegging_card(self, remaining_hand, legal_cards, pegging_state,
                            my_score=0, opp_score=0):
        """Choose a card to play using epsilon-greedy with illegal action masking.

        Args:
            remaining_hand: cards still in hand
            legal_cards: subset that can legally be played
            pegging_state: PeggingRound object
            my_score: current game score for this player (for state encoding)
            opp_score: current game score for the opponent (for state encoding)
        """
        legal_indices = [remaining_hand.index(c) for c in legal_cards]

        if self.training:
            self.pegging_steps += 1
            eps = self._epsilon(self.pegging_steps)
            if random.random() < eps:
                return random.choice(legal_cards)

        state = encode_pegging_state(
            my_remaining=remaining_hand,
            all_played_cards=pegging_state.played_cards,
            current_sequence=pegging_state.current_sequence,
            running_total=pegging_state.running_total,
            my_score=my_score,
            opp_score=opp_score,
        )

        with torch.no_grad():
            q_values = self.pegging_q(torch.FloatTensor(state))
            mask = torch.full((4,), float("-inf"))
            for i in legal_indices:
                mask[i] = 0.0
            masked_q = q_values + mask
            action_idx = masked_q.argmax().item()

        return remaining_hand[action_idx]

    def discard_qvalues(self, hand, is_my_crib):
        """Return all 15 discard options sorted by Q-value descending.

        Returns: list of (combo_indices, q_value) tuples
        """
        state = encode_discard_state(hand, is_my_crib)
        with torch.no_grad():
            q = self.discard_q(torch.FloatTensor(state))
        return sorted(enumerate(q.tolist()), key=lambda x: -x[1])

    def sync_target_networks(self):
        """Copy Q-network weights to target networks."""
        self.discard_target.load_state_dict(self.discard_q.state_dict())
        self.pegging_target.load_state_dict(self.pegging_q.state_dict())

    def save(self, path):
        """Save model weights."""
        torch.save(
            {
                "discard_q": self.discard_q.state_dict(),
                "pegging_q": self.pegging_q.state_dict(),
                "discard_steps": self.discard_steps,
                "pegging_steps": self.pegging_steps,
            },
            path,
        )

    def load(self, path):
        """Load model weights."""
        checkpoint = torch.load(path, weights_only=True)
        self.discard_q.load_state_dict(checkpoint["discard_q"])
        self.discard_target.load_state_dict(checkpoint["discard_q"])
        self.pegging_q.load_state_dict(checkpoint["pegging_q"])
        self.pegging_target.load_state_dict(checkpoint["pegging_q"])
        self.discard_steps = checkpoint["discard_steps"]
        self.pegging_steps = checkpoint["pegging_steps"]
