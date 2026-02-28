import random
from abc import ABC, abstractmethod
from itertools import combinations

# All 15 possible ways to choose 2 cards from a 6-card hand (by index)
DISCARD_COMBOS = list(combinations(range(6), 2))


class BaseAgent(ABC):
    """Abstract base class for cribbage agents."""

    @abstractmethod
    def choose_discard(self, hand, is_my_crib):
        """Choose 2 cards to discard from a 6-card hand.

        Args:
            hand: sorted list of 6 card ints (0-51)
            is_my_crib: True if discards go to this player's crib

        Returns:
            tuple of 2 indices (into the 6-card hand) to discard
        """
        pass

    @abstractmethod
    def choose_pegging_card(self, remaining_hand, legal_cards, pegging_state,
                            my_score=0, opp_score=0):
        """Choose a card to play during pegging.

        Args:
            remaining_hand: list of cards still in hand
            legal_cards: subset of remaining_hand that can be played (won't exceed 31)
            pegging_state: PeggingRound object (for state info)
            my_score: current game score for this player
            opp_score: current game score for the opponent

        Returns:
            a card (int 0-51) from legal_cards
        """
        pass


class RandomAgent(BaseAgent):
    """Agent that makes random legal moves."""

    def choose_discard(self, hand, is_my_crib):
        return random.choice(DISCARD_COMBOS)

    def choose_pegging_card(self, remaining_hand, legal_cards, pegging_state,
                            my_score=0, opp_score=0):
        return random.choice(legal_cards)
