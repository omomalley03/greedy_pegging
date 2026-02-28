import numpy as np

from ..game import CribbageGame
from ..agents.base import RandomAgent


def evaluate_vs_random(agent, num_games=1000):
    """Evaluate an agent against a RandomAgent.

    Plays num_games with agent as player 0, then num_games as player 1,
    to account for first-dealer advantage.

    Returns:
        dict with win_rate, avg_score_diff, avg_hands_per_game
    """
    random_agent = RandomAgent()
    wins = 0
    score_diffs = []
    hands_played = []

    for _ in range(num_games // 2):
        # Agent as player 0
        game = CribbageGame(agent, random_agent)
        winner = game.play_game()
        if winner == 0:
            wins += 1
        score_diffs.append(game.scores[0] - game.scores[1])
        hands_played.append(game.hands_played)

    for _ in range(num_games // 2):
        # Agent as player 1
        game = CribbageGame(random_agent, agent)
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
