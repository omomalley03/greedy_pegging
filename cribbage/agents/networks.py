import torch
import torch.nn as nn


class DiscardQNetwork(nn.Module):
    """Q-network for discard decisions.

    Input: 53-dim state (52 binary card indicators + 1 crib flag)
    Output: 15 Q-values (one per possible discard pair)
    """

    def __init__(self, state_dim=53, hidden_dim=256, num_actions=15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, state):
        return self.net(state)


class PeggingQNetwork(nn.Module):
    """Q-network for pegging decisions.

    Input: 121-dim state (card vectors + game features)
    Output: 4 Q-values (one per possible card slot in hand)
    """

    def __init__(self, state_dim=121, hidden_dim=256, num_actions=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, state):
        return self.net(state)
