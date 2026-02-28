import numpy as np

from ..game import CribbageGame
from ..agents.base import RandomAgent, GreedyAgent


def _evaluate(agent, opponent, num_games):
    """Play num_games split evenly between agent-as-p0 and agent-as-p1.

    Returns:
        dict with win_rate, avg_score_diff, avg_hands_per_game
    """
    wins = 0
    score_diffs = []
    hands_played = []

    for _ in range(num_games // 2):
        game = CribbageGame(agent, opponent)
        winner = game.play_game()
        if winner == 0:
            wins += 1
        score_diffs.append(game.scores[0] - game.scores[1])
        hands_played.append(game.hands_played)

    for _ in range(num_games // 2):
        game = CribbageGame(opponent, agent)
        winner = game.play_game()
        if winner == 1:
            wins += 1
        score_diffs.append(game.scores[1] - game.scores[0])
        hands_played.append(game.hands_played)

    return {
        "win_rate": wins / num_games,
        "avg_score_diff": np.mean(score_diffs),
        "avg_hands_per_game": np.mean(hands_played),
    }


def evaluate_vs_random(agent, num_games=1000):
    """Evaluate agent win rate against a RandomAgent."""
    return _evaluate(agent, RandomAgent(), num_games)


def evaluate_vs_greedy(agent, num_games=1000):
    """Evaluate agent win rate against a GreedyAgent."""
    return _evaluate(agent, GreedyAgent(), num_games)
