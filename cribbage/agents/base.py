import random
from abc import ABC, abstractmethod
from itertools import combinations

from ..scoring import score
from ..cards import card_count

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


class GreedyAgent(BaseAgent):
    """Heuristic agent that maximises expected hand value when discarding,
    and scores the most immediate points when pegging.

    Discard strategy:
      For each of the 15 keep/discard combinations, compute the average
      score(kept, upcard) over all 46 possible upcards not in the hand.
      Pick the combination with the highest expected hand score.

    Pegging strategy:
      Play the legal card that scores the most immediate points.
      Ties broken randomly.
    """

    def choose_discard(self, hand, is_my_crib):
        possible_upcards = [c for c in range(52) if c not in hand]
        best_combo = None
        best_value = float("-inf")

        for combo in DISCARD_COMBOS:
            kept = [hand[i] for i in range(6) if i not in combo]
            hand_ev = sum(score(kept, up, crib=False) for up in possible_upcards) / len(possible_upcards)
            if hand_ev > best_value:
                best_value = hand_ev
                best_combo = combo

        return best_combo

    def choose_pegging_card(self, remaining_hand, legal_cards, pegging_state,
                            my_score=0, opp_score=0):
        best_pts = -1
        best_cards = []

        for card in legal_cards:
            pts = self._score_if_played(card, pegging_state)
            if pts > best_pts:
                best_pts = pts
                best_cards = [card]
            elif pts == best_pts:
                best_cards.append(card)

        return random.choice(best_cards)

    def _score_if_played(self, card, pegging_state):
        """Simulate playing a card and return points scored, without mutating state."""
        new_total = pegging_state.running_total + card_count(card)
        new_seq = pegging_state.current_sequence + [card]
        pts = 0
        if new_total == 15:
            pts += 2
        if new_total == 31:
            pts += 2
        # Pairs: count consecutive matching ranks from tail
        last_rank = card % 13
        pair_count = 0
        for c in reversed(new_seq[:-1]):
            if c % 13 == last_rank:
                pair_count += 1
            else:
                break
        pts += pair_count * (pair_count + 1)
        # Runs: check suffixes of new_seq for consecutive ranks
        for length in range(len(new_seq), 2, -1):
            suffix = new_seq[-length:]
            ranks = sorted(c % 13 for c in suffix)
            if all(ranks[i + 1] - ranks[i] == 1 for i in range(len(ranks) - 1)):
                pts += length
                break
        return pts
