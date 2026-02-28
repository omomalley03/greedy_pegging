from itertools import combinations

from .cards import value_suit, show_hand


def count_fifteens(cards, verbose=False):
    """Count all subsets of cards (2-5 cards) that sum to 15. Each scores 2 points."""
    reward = 0
    for r in range(2, 6):
        for subhand in combinations(cards, r):
            card_counts = [value_suit(card)[2] for card in subhand]
            if sum(card_counts) == 15:
                if verbose:
                    print(f"15 for 2 : {show_hand(subhand)}")
                reward += 2
    return reward


def count_pairs(cards, verbose=False):
    """Count all pairs of cards with matching rank. Each pair scores 2 points."""
    reward = 0
    for duo in combinations(cards, 2):
        if duo[0] % 13 == duo[1] % 13:
            reward += 2
            if verbose:
                print(f"pair for 2 : {show_hand(duo)}")
    return reward


def count_runs(cards, verbose=False):
    """Count runs (3+ consecutive ranks). Scores equal to run length."""
    reward = 0
    denoms = sorted(card % 13 for card in cards)
    for run_size in [5, 4, 3]:
        for subhand in combinations(denoms, run_size):
            diffs = [subhand[i + 1] - subhand[i] for i in range(len(subhand) - 1)]
            if min(diffs) == max(diffs) == 1:
                if verbose:
                    print(f"Run for {run_size} : {list(subhand)}")
                reward += run_size
        if reward:  # if a big run is found, don't count smaller sub-runs
            return reward
    return reward


def count_flush(hand, upcard, crib=False):
    """Score flush. 4 in hand = 4 pts (not in crib), 5 with upcard = 5 pts."""
    hand_suits = [card // 13 for card in hand]
    upcard_suit = upcard // 13
    if crib:
        if all(s == hand_suits[0] for s in hand_suits) and upcard_suit == hand_suits[0]:
            return 5
        return 0
    if all(s == hand_suits[0] for s in hand_suits):
        if upcard_suit == hand_suits[0]:
            return 5
        return 4
    return 0


def his_knobs(hand, upcard, verbose=False):
    """Jack in hand matching upcard suit = 1 point."""
    for card in hand:
        if card % 13 == 10:  # Jack
            if card // 13 == upcard // 13:  # same suit as upcard
                if verbose:
                    print(f"1 for his knobs : {show_hand([card, upcard])}")
                return 1
    return 0


def score(hand, upcard, crib=False, verbose=False):
    """Total score for a 4-card hand + upcard."""
    five_cards = hand + [upcard]
    return (
        count_fifteens(five_cards, verbose)
        + count_pairs(five_cards, verbose)
        + count_runs(five_cards, verbose)
        + his_knobs(hand, upcard, verbose)
        + count_flush(hand, upcard, crib)
    )
